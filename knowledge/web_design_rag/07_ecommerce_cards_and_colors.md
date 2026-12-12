# E-Commerce Product Cards, Color Harmony & Verified Product Photos

## 1. Card Color Harmony & Surface Elevation
- **Canvas:** `#060913` deep midnight slate; **Card Surface:** `bg-slate-900/65 backdrop-blur-xl border border-white/10`.
- **Category Accent Colors:**
  - Flagship / New Arrival Badge: `bg-cyan-500/20 text-cyan-300 border border-cyan-400/30`
  - Discount / Flash Sale Badge: `bg-rose-500/20 text-rose-300 border border-rose-400/30`
  - In-Stock / Eco Badge: `bg-emerald-500/20 text-emerald-300 border border-emerald-400/30`
- **Hover Animation:** Card lifts (`hover:-translate-y-2 hover:border-cyan-400/40 hover:shadow-2xl hover:shadow-cyan-500/15 transition-all duration-300`), while product image smoothly zooms (`group-hover:scale-110 transition-transform duration-500`).

## 2. High-Converting Product Card Anatomy
Every product card must include:
1. `aspect-[4/3] overflow-hidden rounded-xl relative` image container with floating top-left badge and top-right wishlist heart button.
2. Category micro-label + product title (`font-semibold text-white text-lg`).
3. Star rating (`4.9 ★ (128)`) + short 1-line feature highlight.
4. Interactive **Color Swatch Picker** (3 clickable colored dots that ring-highlight the active finish).
5. Price (`$299` + optional strikethrough `$349`) + animated **"Add to Cart"** button that flashes `"Added ✓"` on click.

## 3. Verified Unsplash E-Commerce Tech & Lifestyle Product URLs
- **Wireless ANC Headphones:** `https://images.unsplash.com/photo-1505740420928-5e560c06d30e?auto=format&fit=crop&w=900&q=80`
- **Minimalist Smart Watch:** `https://images.unsplash.com/photo-1523275335684-37898b6baf30?auto=format&fit=crop&w=900&q=80`
- **Mechanical Gaming Keyboard:** `https://images.unsplash.com/photo-1587829741301-dc798b83add3?auto=format&fit=crop&w=900&q=80`
- **Ultrabook Developer Laptop:** `https://images.unsplash.com/photo-1517336714731-489689fd1ca8?auto=format&fit=crop&w=900&q=80`
- **Mirrorless Studio Camera:** `https://images.unsplash.com/photo-1516035069371-29a1b244cc32?auto=format&fit=crop&w=900&q=80`
- **Smart Desk Speaker / Audio:** `https://images.unsplash.com/photo-1545454675-3531b543be5d?auto=format&fit=crop&w=900&q=80`
- Always add `loading="lazy"` and an `onerror` fallback gradient background so no broken image ever shows.
