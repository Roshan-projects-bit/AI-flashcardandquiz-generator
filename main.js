// main.js
// 1) auto-dismiss alerts
// 2) show a "working" overlay on long-running forms so the user doesn't
//    click Generate repeatedly while the model is running
// 3) a floating scroll-to-top button that fades in once you've scrolled down
document.addEventListener("DOMContentLoaded", function () {
    setTimeout(function () {
        document.querySelectorAll(".alert").forEach(function (el) {
            bootstrap.Alert.getOrCreateInstance(el).close();
        });
    }, 8000);

    const overlay = document.createElement("div");
    overlay.id = "loading-overlay";
    overlay.innerHTML =
        '<div><div class="spinner-border mb-3" role="status"></div>' +
        '<h5 id="loading-text">Working…</h5>' +
        '<p class="mb-0 small">The first run loads the AI models, so it can take a minute. Please don\'t close this page.</p></div>';
    document.body.appendChild(overlay);

    document.querySelectorAll("form[data-loading]").forEach(function (form) {
        form.addEventListener("submit", function () {
            document.getElementById("loading-text").textContent = form.dataset.loading;
            overlay.classList.add("show");
            form.querySelectorAll("button[type=submit]").forEach(function (b) { b.disabled = true; });
        });
    });

    // Scroll-to-top button (markup lives in base.html as #scroll-top)
    const scrollBtn = document.getElementById("scroll-top");
    if (scrollBtn) {
        window.addEventListener("scroll", function () {
            scrollBtn.classList.toggle("show", window.scrollY > 320);
        });
        scrollBtn.addEventListener("click", function () {
            window.scrollTo({ top: 0, behavior: "smooth" });
        });
    }
});
