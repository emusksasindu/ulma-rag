// Interactive Website Patterns: Scroll-Reveal, KPI Count-Up, Tabs, Simulator & Copy Toast

function initScrollReveal() {
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12 }
  );
  document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));
}

function initAnimatedCounters() {
  document.querySelectorAll("[data-counter]").forEach((el) => {
    const target = parseFloat(el.getAttribute("data-counter") || "0");
    const suffix = el.getAttribute("data-suffix") || "";
    const decimals = String(target).includes(".") ? String(target).split(".")[1].length : 0;
    const start = performance.now();
    const duration = 1100;

    function tick(now) {
      const progress = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      el.textContent = (target * eased).toFixed(decimals) + suffix;
      if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  });
}

function initTabExplorer() {
  const buttons = document.querySelectorAll("[data-tab]");
  const panels = document.querySelectorAll("[data-tab-panel]");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-tab");
      buttons.forEach((b) => {
        const active = b.getAttribute("data-tab") === key;
        b.classList.toggle("bg-cyan-500/20", active);
        b.classList.toggle("text-cyan-300", active);
        b.classList.toggle("border-cyan-400/40", active);
        b.classList.toggle("bg-white/5", !active);
        b.classList.toggle("text-slate-300", !active);
      });
      panels.forEach((p) => {
        p.classList.toggle("hidden", p.getAttribute("data-tab-panel") !== key);
      });
    });
  });
}

function initCopyBibtex(buttonId, bibtexText, toastId) {
  const btn = document.getElementById(buttonId);
  const toast = document.getElementById(toastId);
  if (!btn) return;
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bibtexText);
      if (toast) {
        toast.classList.remove("opacity-0", "pointer-events-none");
        setTimeout(() => toast.classList.add("opacity-0", "pointer-events-none"), 2400);
      }
    } catch (_err) {
      // Fallback ignored gracefully
    }
  });
}
