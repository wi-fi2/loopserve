import "@fontsource/geist-sans/latin-400.css";
import "@fontsource/geist-sans/latin-500.css";
import "@fontsource/geist-sans/latin-600.css";
import "@fontsource/jetbrains-mono/latin-400.css";
import "@fontsource/jetbrains-mono/latin-500.css";
import "./style.css";

// Interactives load only when they come near the viewport.
async function load(el: HTMLElement) {
  const kind = el.dataset.mount ?? "";
  try {
    if (kind === "stepper") (await import("./stepper")).mount(el);
    else if (kind === "explorer") (await import("./explorer")).mount(el);
    else (await import("./charts")).mount(el, kind);
  } catch (err) {
    el.innerHTML = `<p class="noscript">This part of the page did not load (${(err as Error).message}). The numbers are in the repository's results/ folder.</p>`;
  }
}

const mounts = Array.from(document.querySelectorAll<HTMLElement>("[data-mount]"));
if ("IntersectionObserver" in window) {
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        io.unobserve(e.target);
        load(e.target as HTMLElement);
      }
    },
    { rootMargin: "300px 0px" },
  );
  mounts.forEach((m) => io.observe(m));
} else {
  mounts.forEach(load);
}
