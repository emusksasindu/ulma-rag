# Background Images, Glass Blur Layers & Parallax Effects

## 1. Full-Bleed Hero Background Image + Blur + Animated Layer Behind Content
Stack three `absolute inset-0` layers inside a `relative overflow-hidden` section:
1. **Parallax Background Image Layer (`z-0`):**
   ```html
   <div class="absolute inset-0 z-0 overflow-hidden">
     <img src="https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=1600&q=80"
          data-parallax="0.28"
          alt="Futuristic hardware background"
          class="w-full h-[120%] -top-[10%] relative object-cover opacity-40 scale-105 will-change-transform" />
     <div class="absolute inset-0 bg-gradient-to-b from-slate-950/75 via-slate-950/60 to-slate-950"></div>
   </div>
   ```
2. **Animated Ambient Blur Orbs Behind Glass (`z-10 pointer-events-none`):**
   - Place 2–3 blurred gradient spheres (`w-96 h-96 rounded-full blur-3xl opacity-30 orb-animate`) using `#22D3EE` (cyan), `#818CF8` (indigo), and `#F472B6` (rose) so they glow softly behind frosted cards.
3. **Foreground Frosted Glass Content (`relative z-20`):**
   - Wrap foreground hero panels in `bg-slate-900/45 backdrop-blur-2xl border border-white/15 rounded-3xl shadow-2xl`.

## 2. Smooth GPU-Accelerated Parallax Scrolling (Vanilla JS)
Use `requestAnimationFrame` + `translate3d` (never `top`/`background-position` which cause jank):
```js
function initParallax() {
  const layers = document.querySelectorAll("[data-parallax]");
  let ticking = false;
  window.addEventListener("scroll", () => {
    if (!ticking) {
      requestAnimationFrame(() => {
        const y = window.scrollY;
        layers.forEach((el) => {
          const speed = parseFloat(el.getAttribute("data-parallax") || "0.2");
          el.style.transform = `translate3d(0, ${(y * speed).toFixed(1)}px, 0) scale(1.06)`;
        });
        ticking = false;
      });
      ticking = true;
    }
  }, { passive: true });
}
```
- Respect `@media (prefers-reduced-motion: reduce)` by skipping parallax transforms when reduced motion is enabled.
