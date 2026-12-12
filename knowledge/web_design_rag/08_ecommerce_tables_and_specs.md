# E-Commerce Comparison Tables & Spec Grids

## 1. Responsive Glassmorphic Table Structure
- Always wrap `<table>` inside `<div class="overflow-x-auto rounded-2xl border border-white/10 bg-slate-900/60 backdrop-blur-xl shadow-2xl">`.
- **Header (`<thead>`):** Sticky subtle slate header (`bg-slate-900/90 text-xs uppercase tracking-wider text-slate-400 border-b border-white/10`).
- **Rows (`<tbody>`):** Crisp dividers (`divide-y divide-white/5`) with smooth row hover (`hover:bg-cyan-500/5 transition-colors duration-200`).
- **Highlighted Recommended Column:** Give the flagship/best-value tier a subtle cyan tint (`bg-cyan-500/10 text-cyan-200 font-semibold`) and a `"Best Value"` pill badge.

## 2. Status Pills, Spec Badges & Alignment
- Left-align text/product names, right-align prices and numeric specs (`font-mono tabular-nums`).
- **Stock / Shipping Status Pills:**
  - In Stock: `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-400/25"><span class="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>In Stock</span>`
  - Limited Stock: `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-amber-500/15 text-amber-300 border border-amber-400/25">Low Stock</span>`
- Include an interactive **Tier / Category Filter** or **Sort by Price / Rating** button above the comparison table so users can dynamically reorder rows.
