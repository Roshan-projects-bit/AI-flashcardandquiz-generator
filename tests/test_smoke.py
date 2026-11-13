"""
tests/test_smoke.py
---------------------
End-to-end test of the whole Flask app WITHOUT downloading any AI model.
The three neural components (Flan-T5, the QA verifier, MiniLM embeddings)
are replaced by tiny deterministic stand-ins; everything else - upload,
PDF/PPTX/TXT parsing, cleaning, chunking, definition + candidate
extraction, dedupe, distractors, database, routes, PowerPoint export -
runs for real.

Run:  python -m unittest tests.test_smoke -v
"""

import hashlib
import io
import os
import re
import sys
import tempfile
import types
import unittest

import numpy as np

# ---------------------------------------------------------------- stand-ins
_fake_st = types.ModuleType("sentence_transformers")


class _FakeEmbedder:
    """Bag-of-words hashing vectors: similar wording -> similar vectors."""
    def encode(self, texts, **_):
        out = np.zeros((len(texts), 96))
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 96] += 1
        return out


_fake_st.SentenceTransformer = lambda *_a, **_k: _FakeEmbedder()
sys.modules["sentence_transformers"] = _fake_st

_fake_loader = types.ModuleType("app.generation.model_loader")
_fake_loader.FINETUNED = False


def _fake_generate_batch(prompts, max_new_tokens=40, num_beams=None, num_return_sequences=1):
    outs = []
    for p in prompts:
        ctx = p.split("context:")[-1] if "context:" in p else p.split("Passage:")[-1]
        gist = " ".join(ctx.split()[:6]).rstrip(".,")
        outs.append([f"Which idea is discussed in: {gist}?"] * num_return_sequences
                    if "distractors" not in p else ["alpha term; beta term; gamma term"])
    return outs


_fake_loader.generate_batch = _fake_generate_batch
_fake_loader.is_using_finetuned_model = lambda: _fake_loader.FINETUNED
sys.modules["app.generation.model_loader"] = _fake_loader

_fake_verifier = types.ModuleType("app.generation.verifier")
_fake_verifier.score_questions = lambda qs, ctxs, ans: (ans, [1.0] * len(qs))
sys.modules["app.generation.verifier"] = _fake_verifier

# ---------------------------------------------------------------- test data
NOTES = """Unit 1: Information Systems

Data vs Information
\u2022 Data refers to raw facts (numbers, symbols, text) without meaning.
\u2022 Information is processed data that is meaningful and useful.

Information System
\u2022 An information system is a set of components that collect, process, store and distribute information to support decision-making in an organization.
\u2022 A Transaction Processing System (TPS) records the daily business transactions of an organization such as sales and payroll.
\u2022 A Decision Support System (DSS) helps managers analyse data and choose between alternatives when solving semi-structured problems.
\u2022 Management Information Systems produce summary reports for middle managers from data collected by the transaction processing systems.

Why do organizations need information systems?
\u2022 Organizations need accurate information for better decision-making and faster communication.
\u2022 Executive Information Systems give senior managers a view of overall company performance and external trends.
\u2022 Office automation systems improve the productivity of clerical staff through word processing, scheduling and email.
\u2022 Expert systems capture the knowledge of human specialists and apply it to diagnose problems or recommend actions.
Page 3
"""


class SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.mkdtemp()
        from app.config import Config
        Config.SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(tmp, 'test.db')}"
        Config.UPLOAD_FOLDER = os.path.join(tmp, "uploads")
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        from app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()
        # every route requires a logged-in user: register, then log in
        cls.client.post("/register", data={"username": "tester", "email": "t@example.com",
                                           "password": "password123", "confirm_password": "password123"})
        cls.client.post("/login", data={"identifier": "tester", "password": "password123"})

    # ---- helpers
    def _upload(self, name, data):
        r = self.client.post("/upload", data={"document": (io.BytesIO(data), name)},
                             content_type="multipart/form-data", follow_redirects=False)
        self.assertEqual(r.status_code, 302, r.data[:300])
        return int(r.headers["Location"].rstrip("/").split("/")[-1])

    def _pptx_bytes(self):
        from pptx import Presentation
        prs = Presentation()
        for title, body in [("Data vs Information", "Data refers to raw facts without any meaning.\nInformation is processed data that is meaningful and useful."),
                            ("Systems", "A Decision Support System (DSS) helps managers analyse data and choose between alternatives.")]:
            s = prs.slides.add_slide(prs.slide_layouts[1])
            s.shapes.title.text = title
            s.placeholders[1].text = body
        buf = io.BytesIO(); prs.save(buf); return buf.getvalue()

    # ---- text pipeline
    def test_1_cleaner_and_chunker(self):
        from app.nlp.cleaner import clean_text
        from app.nlp.chunker import split_into_chunks
        from app.nlp.sentences import chunk_sentences
        cleaned = clean_text(NOTES)
        self.assertNotIn("\u2022", cleaned)
        self.assertNotIn("Page 3", cleaned)
        self.assertNotIn("Data vs Information\n", cleaned)          # 3-word heading dropped
        self.assertIn("Data refers to raw facts (numbers, symbols, text) without meaning.", cleaned)
        chunks = split_into_chunks(cleaned)
        self.assertGreaterEqual(len(chunks), 2)
        for c in chunks:                                             # every line is a whole sentence
            for s in chunk_sentences(c):
                self.assertTrue(s.endswith((".", "?", "!", ":", ";")), s)

    def test_2_pptx_extraction(self):
        from app.nlp.extractor import extract_text
        path = os.path.join(tempfile.mkdtemp(), "x.pptx")
        open(path, "wb").write(self._pptx_bytes())
        text = extract_text(path, "pptx")
        self.assertIn("Data refers to raw facts", text)
        self.assertIn("Decision Support System", text)

    # ---- full flows
    def test_3_flashcards_no_duplicates_and_quality(self):
        doc = self._upload("notes.txt", NOTES.encode())
        self.client.post(f"/document/{doc}/flashcards/generate", data={"count": 8})
        self.client.post(f"/document/{doc}/flashcards/generate", data={"count": 8})   # second click
        from app.models import Flashcard
        with self.app.app_context():
            cards = Flashcard.query.filter_by(document_id=doc).all()
            questions = [c.question.lower() for c in cards]
        self.assertGreater(len(cards), 4)
        self.assertEqual(len(questions), len(set(questions)), "duplicate flashcards!")
        self.assertIn("what is information?", questions)
        self.assertTrue(all(q.endswith("?") for q in questions))
        # definition cards answer with the full sentence
        with self.app.app_context():
            info = Flashcard.query.filter_by(document_id=doc, question="What is information?").first()
            self.assertTrue(info.answer.startswith("Information is processed data"))

    def test_4_generate_without_topic_field(self):
        doc = self._upload("notes2.txt", NOTES.encode())
        r = self.client.post(f"/document/{doc}/flashcards/generate", data={"count": 4}, follow_redirects=True)
        self.assertEqual(r.status_code, 200)
        self.assertNotIn(b"Focus topic", self.client.get(f"/document/{doc}").data)
        self.assertIn(b"Back to Home", self.client.get(f"/document/{doc}").data)

    def test_5_quiz_types_and_structure(self):
        for finetuned in (False, True):
            _fake_loader.FINETUNED = finetuned
            doc = self._upload(f"quiz{finetuned}.txt", NOTES.encode())
            r = self.client.post(f"/document/{doc}/quiz/generate",
                                 data={"types": ["mcq", "true_false", "fill_blank"], "per_type": 3})
            self.assertEqual(r.status_code, 302, r.data[:300])
            from app.models import Quiz
            with self.app.app_context():
                quiz = Quiz.query.filter_by(document_id=doc).first()
                qs = quiz.active_questions
                kinds = {q.question_type for q in qs}
                self.assertTrue(kinds <= {"mcq", "true_false"}, kinds)      # no fill-in-the-blank
                self.assertIn("mcq", kinds)
                self.assertIn("true_false", kinds)
                for q in qs:
                    if q.question_type == "mcq":
                        ch = q.get_choices()
                        self.assertEqual(len(ch), 4)
                        self.assertEqual(len({c.lower() for c in ch}), 4)
                        self.assertIn(q.correct_answer, ch)
                        self.assertFalse(any("none of the above" in c.lower() for c in ch))
                    else:
                        self.assertIn(q.correct_answer, ("True", "False"))
        _fake_loader.FINETUNED = False

    def test_6_take_submit_history_export(self):
        doc = self._upload("notes3.txt", NOTES.encode())
        self.client.post(f"/document/{doc}/flashcards/generate", data={"count": 6})
        self.client.post(f"/document/{doc}/quiz/generate", data={"types": ["mcq", "true_false"], "per_type": 3})
        from app.models import Quiz
        with self.app.app_context():
            quiz = Quiz.query.filter_by(document_id=doc).first()
            qid = quiz.id
            answers = {f"question_{q.id}": q.correct_answer for q in quiz.active_questions}
        self.assertEqual(self.client.get(f"/quiz/{qid}/take").status_code, 200)
        r = self.client.post(f"/quiz/{qid}/submit", data=answers)
        self.assertIn(f"{len(answers)} / {len(answers)}".encode(), r.data)   # all correct -> full score
        self.assertEqual(self.client.get(f"/quiz/{qid}/history").status_code, 200)
        self.assertEqual(self.client.get(f"/document/{doc}").status_code, 200)

        from pptx import Presentation
        for url in (f"/document/{doc}/flashcards/export", f"/quiz/{qid}/export"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 200)
            self.assertIn("presentationml", r.mimetype)
            self.assertGreater(len(Presentation(io.BytesIO(r.data)).slides), 2)

    def test_7_pptx_upload(self):
        doc = self._upload("lecture.pptx", self._pptx_bytes())
        self.client.post(f"/document/{doc}/flashcards/generate", data={"count": 3})
        from app.models import Flashcard
        with self.app.app_context():
            self.assertGreaterEqual(Flashcard.query.filter_by(document_id=doc).count(), 1)

    def test_8_prompts_match_training_script(self):
        """The Colab script must build training prompts identical to the app's."""
        from app.generation import prompts
        from colab_training import finetune_flan_t5 as ft
        self.assertEqual(ft.qg_prompt("A", "B C."), prompts.qg_prompt("A", "B C."))
        self.assertEqual(ft.distractor_prompt("Q?", "A", "B."), prompts.distractor_prompt("Q?", "A", "B."))
        self.assertEqual(ft.format_distractor_target(["x", "y", "z"]), prompts.format_distractor_target(["x", "y", "z"]))
        from app.nlp.sentences import split_sentence_spans
        txt = "Dr. Smith uses e.g. tools. It works! Does it? Yes, J. Doe agrees. Version 3.5 is new."
        self.assertEqual(ft.split_sentence_spans(txt), split_sentence_spans(txt))

    def test_9_training_data_builders(self):
        """Colab data builders produce well-formed examples (fake rows, no downloads)."""
        from colab_training import finetune_flan_t5 as ft
        ctx = ("Photosynthesis takes place in the chloroplasts of plant cells. Chlorophyll absorbs sunlight. "
               "The energy is stored as glucose. Oxygen is released as a by-product.")
        squad = [{"context": ctx, "question": "Where does photosynthesis take place in plant cells?",
                  "answers": {"text": ["chloroplasts"], "answer_start": [ctx.index("chloroplasts")]}}] * 3
        ex = ft.build_qg_from_squad(squad, 5)
        self.assertEqual(len(ex), 3)
        self.assertTrue(ex[0]["input"].startswith("generate question: answer: chloroplasts context: "))
        self.assertIn("chloroplasts", ex[0]["input"])
        self.assertTrue(ex[0]["target"].endswith("?"))

        sciq = [{"question": "What pigment absorbs sunlight in plants?", "correct_answer": "chlorophyll",
                 "distractor1": "melanin", "distractor2": "keratin", "distractor3": "hemoglobin",
                 "support": ctx}]
        d = ft.build_dis_from_sciq(sciq, 5)
        self.assertEqual(len(d), 1)
        self.assertEqual(sorted(x.strip() for x in d[0]["target"].split(";")), ["hemoglobin", "keratin", "melanin"])
        self.assertTrue(d[0]["input"].startswith("generate distractors: question:"))

        race = [{"article": ctx, "question": "What is released by photosynthesis?", "answer": "B",
                 "options": ["Carbon", "Oxygen", "Nitrogen", "Helium"]}]
        self.assertEqual(len(ft.build_dis_from_race(race, 5)), 1)
        # leaked answer / trivial question is rejected
        bad = [{"context": ctx, "question": "chloroplasts?", "answers": {"text": ["chloroplasts"], "answer_start": [ctx.index("chloroplasts")]}}]
        self.assertEqual(ft.build_qg_from_squad(bad, 5), [])


    def test_10_coverage_spans_whole_document(self):
        """A document with far more chunks than one generation request asks
        for should still get items spread across its full length, not just
        the first few chunks (regression test for the round-robin bug)."""
        paras = [f"UnitX{i} Process Handler (PH{i}) is responsible for managing task {i} across "
                f"the organization. It coordinates subsystem {i} during normal daily operation."
                for i in range(40)]
        doc = self._upload("spread.txt", "\n\n".join(paras).encode())
        from app.models import Document
        with self.app.app_context():
            chunks = Document.query.get(doc).chunks
            self.assertGreater(len(chunks), 8)
            from app.generation.flashcard_generator import generate_flashcards
            cards, _ = generate_flashcards(chunks, num_cards=10)
        indices_mentioned = set()
        for c in cards:
            for m in re.findall(r"PH(\d+)", c["question"] + " " + c["answer"]):
                indices_mentioned.add(int(m))
        self.assertTrue(any(i >= 20 for i in indices_mentioned),
                        f"no items from the second half of the document: {sorted(indices_mentioned)}")

    def test_11_heading_regex_does_not_eat_real_sentences(self):
        """A sentence that merely STARTS with a heading-like word ('Chapter 5
        covers...') must survive cleaning; only a bare heading should be
        dropped (regression test for the over-eager heading filter)."""
        from app.nlp.cleaner import clean_text
        real_sentence = "Chapter 5 covers memory management techniques in modern operating systems."
        bare_heading = "Unit 1: Information Systems"
        self.assertIn(real_sentence, clean_text(real_sentence))
        self.assertNotIn("Information Systems", clean_text(bare_heading))

    # ---- authentication
    def test_12_auth_flow_and_isolation(self):
        anon = self.app.test_client()
        # protected pages bounce to login and remember where you were going
        r = anon.get("/")
        self.assertEqual(r.status_code, 302)
        self.assertIn("/login?next=%2F", r.headers["Location"])

        reg = {"username": "alice", "email": "Alice@Example.com", "password": "secret-pass-1",
               "confirm_password": "secret-pass-1"}
        # validation: mismatch / short / bad email / duplicate
        self.assertEqual(anon.post("/register", data={**reg, "confirm_password": "x"}).status_code, 400)
        self.assertEqual(anon.post("/register", data={**reg, "password": "short", "confirm_password": "short"}).status_code, 400)
        self.assertEqual(anon.post("/register", data={**reg, "email": "nope"}).status_code, 400)
        r = anon.post("/register", data=reg)
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.headers["Location"].endswith("/login"))     # register does NOT log in
        self.assertEqual(anon.get("/").status_code, 302)
        r = anon.post("/login", data={"identifier": "alice", "password": "secret-pass-1"})
        self.assertEqual(r.status_code, 302)
        cookie = r.headers.get("Set-Cookie", "")
        self.assertIn("session=", cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        self.assertEqual(anon.get("/").status_code, 200)             # session works
        self.assertEqual(self.app.test_client().post("/register", data={**reg, "username": "ALICE", "email": "z@z.io"}).status_code, 400)

        # logout kills the session
        self.assertEqual(anon.post("/logout").status_code, 302)
        self.assertEqual(anon.get("/").status_code, 302)

        # login: wrong password, then by email (case-insensitive) with next=
        self.assertEqual(anon.post("/login", data={"identifier": "alice", "password": "wrong"}).status_code, 401)
        r = anon.post("/login", data={"identifier": "alice@example.com", "password": "secret-pass-1",
                                      "next": "/document/1", "remember": "on"})
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.headers["Location"].endswith("/document/1"))
        self.assertIn("remember_token=", " ".join(r.headers.get_all("Set-Cookie")))
        anon.post("/logout")
        self.assertEqual(anon.get("/").status_code, 302)             # remember-me cookie must not log us back in
        self.assertIsNone(anon.get_cookie("remember_token"))         # remember cookie is deleted
        # open-redirect attempt is ignored
        r = anon.post("/login", data={"identifier": "alice", "password": "secret-pass-1", "next": "https://evil.com"})
        self.assertNotIn("evil.com", r.headers["Location"])

        # isolation: alice cannot touch tester's document
        doc = self._upload("private.txt", NOTES.encode())            # owned by 'tester'
        self.assertEqual(self.client.get(f"/document/{doc}").status_code, 200)
        for method, url in (("get", f"/document/{doc}"), ("get", f"/document/{doc}/flashcards"),
                            ("post", f"/document/{doc}/delete"), ("post", f"/document/{doc}/flashcards/delete_all")):
            self.assertEqual(getattr(anon, method)(url).status_code, 404, url)
        self.assertNotIn(b"private.txt", anon.get("/").data)


    # ---- admin panel
    def test_13_admin_panel(self):
        from datetime import datetime
        from app.extensions import db
        from app.models import User, Document, Quiz, QuizAttempt

        # data owned by the regular user 'tester'
        with self.app.app_context():
            tester = User.query.filter_by(username="tester").first()
            doc = Document(user_id=tester.id, filename="x.txt", original_filename="biology_notes.txt",
                           file_type="txt", upload_path="x", full_text_length=123)
            db.session.add(doc); db.session.flush()
            quiz = Quiz(document_id=doc.id, title="Cell Quiz")
            db.session.add(quiz); db.session.flush()
            db.session.add(QuizAttempt(quiz_id=quiz.id, score=7, total_questions=10, taken_at=datetime.utcnow()))
            db.session.commit()
            tester_id = tester.id

        # a regular user is refused; a logged-out visitor is sent to login
        self.assertEqual(self.client.get("/admin/").status_code, 403)
        self.assertEqual(self.client.get(f"/admin/users/{tester_id}").status_code, 403)
        self.assertNotIn(b"Admin</a>", self.client.get("/").data)
        self.assertEqual(self.app.test_client().get("/admin/").status_code, 302)

        # grant admin with the CLI command
        admin = self.app.test_client()
        admin.post("/register", data={"username": "boss", "email": "boss@example.com",
                                      "password": "password123", "confirm_password": "password123"})
        runner = self.app.test_cli_runner()
        self.assertIn("now an admin", runner.invoke(args=["make-admin", "boss"]).output)
        self.assertNotEqual(runner.invoke(args=["make-admin", "nobody"]).exit_code, 0)
        admin.post("/login", data={"identifier": "boss", "password": "password123"})

        page = admin.get("/admin/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"tester", page.data)
        self.assertIn(b"t@example.com", page.data)
        self.assertIn(b"Admin</a>", admin.get("/").data)             # navbar link for admins
        self.assertIn(b"tester", admin.get("/admin/?q=test").data)
        self.assertNotIn(b"t@example.com", admin.get("/admin/?q=zzzz").data)

        detail = admin.get(f"/admin/users/{tester_id}")
        self.assertEqual(detail.status_code, 200)
        self.assertIn(b"biology_notes.txt", detail.data)            # uploaded documents
        self.assertIn(b"Cell Quiz", detail.data)                    # quiz history
        self.assertIn(b"7 / 10", detail.data)
        self.assertIn(b"70.0%", detail.data)
        self.assertEqual(admin.get("/admin/users/99999").status_code, 404)

        # ADMIN_USERNAMES env setting grants admin at login
        from app.config import Config
        Config.ADMIN_USERNAMES = {"tester"}
        try:
            self.client.post("/logout")
            self.client.post("/login", data={"identifier": "tester", "password": "password123"})
            self.assertEqual(self.client.get("/admin/").status_code, 200)
        finally:
            Config.ADMIN_USERNAMES = set()
            with self.app.app_context():
                u = User.query.filter_by(username="tester").first(); u.is_admin = False; db.session.commit()
            self.client.post("/logout")
            self.client.post("/login", data={"identifier": "tester", "password": "password123"})


    # ---- displayed times are converted from stored UTC to the local timezone
    def test_14_localtime_filter(self):
        from datetime import datetime
        f = self.app.jinja_env.filters["localtime"]
        self.assertEqual(self.app.config["DISPLAY_TIMEZONE"], "Asia/Kathmandu")
        self.assertEqual(f(datetime(2026, 10, 6, 4, 0)), "2026-10-06 09:45")            # UTC+5:45
        self.assertEqual(f(datetime(2026, 10, 6, 20, 30)), "2026-10-07 02:15")          # crosses midnight
        self.assertEqual(f(datetime(2026, 10, 6, 20, 30), "%Y-%m-%d"), "2026-10-07")
        self.assertEqual(f(None), "-")


    # ---- duplicate uploads are rejected with a message
    def test_15_duplicate_upload_detected(self):
        from app.extensions import db
        from app.models import Document, User
        text = ("Photosynthesis converts light energy into chemical energy stored in glucose. "
                "It takes place inside the chloroplasts of plant cells. "
                "Chlorophyll absorbs mostly red and blue light from the sun.\n\n"
                "Cellular respiration releases the energy stored in glucose as ATP. "
                "It occurs mainly in the mitochondria of eukaryotic cells.").encode()

        def count_docs(username):
            with self.app.app_context():
                uid = User.query.filter_by(username=username).first().id
                return Document.query.filter_by(user_id=uid).count()

        before = count_docs("tester")
        first = self._upload("biology.txt", text)
        self.assertEqual(count_docs("tester"), before + 1)

        # same file again -> not stored twice, warning shown, sent to the existing document
        r = self.client.post("/upload", data={"document": (io.BytesIO(text), "biology.txt")},
                             content_type="multipart/form-data", follow_redirects=True)
        self.assertIn(b"already exists", r.data)
        self.assertIn(b"biology.txt", r.data)
        self.assertEqual(count_docs("tester"), before + 1)

        # renamed copy, different case/spacing -> still a duplicate
        altered = text.upper().replace(b" ", b"  ")
        r = self.client.post("/upload", data={"document": (io.BytesIO(altered), "copy of biology (1).txt")},
                             content_type="multipart/form-data", follow_redirects=True)
        self.assertIn(b"already exists", r.data)
        self.assertEqual(count_docs("tester"), before + 1)

        # a genuinely different document is accepted
        self._upload("chemistry.txt", text + b"\n\nAn acid donates protons while a base accepts protons in solution.")
        self.assertEqual(count_docs("tester"), before + 2)

        # old document with no stored fingerprint (uploaded before this feature) is still detected
        with self.app.app_context():
            Document.query.get(first).content_hash = None
            db.session.commit()
        r = self.client.post("/upload", data={"document": (io.BytesIO(text), "again.txt")},
                             content_type="multipart/form-data", follow_redirects=True)
        self.assertIn(b"already exists", r.data)
        self.assertEqual(count_docs("tester"), before + 2)
        with self.app.app_context():
            self.assertIsNotNone(Document.query.get(first).content_hash)     # backfilled

        # the duplicate leaves no stray file behind in the upload folder
        files = [f for f in os.listdir(self.app.config["UPLOAD_FOLDER"]) if f.endswith("again.txt")]
        self.assertEqual(files, [])

        # another user may upload the same file into their own library
        other = self.app.test_client()
        other.post("/register", data={"username": "carol", "email": "carol@example.com",
                                      "password": "password123", "confirm_password": "password123"})
        other.post("/login", data={"identifier": "carol", "password": "password123"})
        r = other.post("/upload", data={"document": (io.BytesIO(text), "biology.txt")},
                       content_type="multipart/form-data")
        self.assertEqual(r.status_code, 302)
        self.assertEqual(count_docs("carol"), 1)


if __name__ == "__main__":
    unittest.main()
