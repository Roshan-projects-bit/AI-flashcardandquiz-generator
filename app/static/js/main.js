// main.js
// 1) auto-dismiss alerts   2) show a "working" overlay on long-running forms so
// the user doesn't click Generate repeatedly while the model is running.
document.addEventListener("DOMContentLoaded", function () {
    // Show / hide password toggle (eye icon next to a password field)
    document.querySelectorAll("[data-toggle-password]").forEach(function (btn) {
        btn.addEventListener("click", function () {
            const input = btn.closest(".input-group").querySelector("input");
            const show = input.type === "password";
            input.type = show ? "text" : "password";
            btn.querySelector(".icon-show").classList.toggle("d-none", show);
            btn.querySelector(".icon-hide").classList.toggle("d-none", !show);
            const label = show ? "Hide password" : "Show password";
            btn.setAttribute("aria-label", label);
            btn.setAttribute("title", label);
            input.focus();
        });
    });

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
});
