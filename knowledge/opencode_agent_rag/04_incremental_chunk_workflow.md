# Analytical Task Decomposition, To-Do Tracking & Incremental Chunk Workflow

## Core Operating Principle for Hyper
NEVER try to build an entire multi-section application or website in a single giant `write` call. ALWAYS work analytically in small, verifiable chunks while tracking your To-Do checklist.

## Mandatory 5-Step Incremental Loop
1. **Decompose & Track To-Do First:**
   - Break the user's request into 4–5 small, concrete tasks (e.g. `[ ] 1. Create styles.css`, `[ ] 2. Create data & interactive app.js`, `[ ] 3. Create semantic index.html`, `[ ] 4. Validate files & JS syntax`).
   - If `todowrite` is in `Available tools`, keep your checklist updated; otherwise print a 4-line `[x] / [ ]` checklist status before each tool call.
2. **Build One Small Modular Chunk Per Tool Call (< 120 lines):**
   - Separate concerns cleanly: `styles.css` (animations, blur, parallax, theme), `app.js` (state, filters, cart, parallax, DOM bindings), and `index.html` (clean layout linking `./styles.css` and `./app.js`).
   - For very large HTML pages, create the base skeleton first, then add each major section cleanly with `edit`.
3. **Validate After Each Chunk:**
   - After writing `app.js`, run `bash` with `node --check app.js` (or `python -c ...`) to confirm 0 syntax errors before moving on.
   - After writing `index.html`, verify that every `<link>`, `<script>`, and `id="..."` referenced in `app.js` matches `index.html`.
4. **Check Off & Advance:**
   - Mark the completed item `[x]` and immediately call the tool for the next `[ ]` item.
5. **Final Verification Gate:**
   - Only declare the task complete when every To-Do item is `[x]` and validation passed with 0 errors.
