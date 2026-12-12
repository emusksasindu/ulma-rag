# Verified Image Sources & Media Guidelines

## Rules for Adding Images Safely
1. Always wrap images in a fixed aspect container (`aspect-video overflow-hidden rounded-xl relative`) with `class="w-full h-full object-cover transition-transform duration-500 group-hover:scale-105"`.
2. Add `loading="lazy"` and descriptive `alt` text.
3. Add a subtle dark gradient overlay (`bg-gradient-to-t from-slate-950/80 via-slate-950/20 to-transparent`) so overlaid badges remain legible.
4. Always include an `onerror` fallback to a clean inline SVG data URI or gradient background so no broken image icon ever appears offline.

## Verified Reliable Unsplash Photo URLs (Use Directly)
- **Hero / AI Neural Computing:** `https://images.unsplash.com/photo-1677442136019-21780ecad995?auto=format&fit=crop&w=1400&q=80`
- **GPU / Server Infrastructure:** `https://images.unsplash.com/photo-1558494949-ef010cbdcc31?auto=format&fit=crop&w=1200&q=80`
- **Software Engineering & AST Code:** `https://images.unsplash.com/photo-1555066931-4365d14bab8c?auto=format&fit=crop&w=1200&q=80`
- **Data Analytics & Benchmarks:** `https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=1200&q=80`

## Inline SVG Icons (Zero External Dependency)
- Use clean 20x20 `stroke="currentColor" stroke-width="1.8" fill="none"` inline SVGs for lightning/speed, CPU/GPU chip, code-branch, and copy/check icons.
