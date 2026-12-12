# Step-by-Step Interactive Website Testing Workflow

## Mandatory Verification Steps After Building Any Website
1. **Static Structure Check:** Confirm `<!DOCTYPE html>`, closing `</html>`, zero unclosed `<script>`/`<style>` tags, and valid Tailwind CDN + Google Fonts links.
2. **Local Preview Server:** Serve the folder locally (e.g., `python -m http.server 8080`) or open the file via Playwright / Browser MCP.
3. **Interactive & Visual Step Testing:**
   - Check browser console for **0 JavaScript runtime errors** (`ReferenceError`, `TypeError`, syntax errors).
   - Verify all `<img>` tags load (`naturalWidth > 0`) or gracefully trigger fallback visuals.
   - Click every interactive control: navigation links, category filter pills, search input, architecture tabs, sliders, shopping cart drawer (`+`/`-`/remove), and copy buttons.
   - Verify responsive layout at both desktop (`1440px`) and mobile (`390px`) viewports.
4. **Self-Healing Fix Loop:** If any console error, broken image, or layout overflow is detected, patch the exact line and re-test until all checks pass with 0 errors.
