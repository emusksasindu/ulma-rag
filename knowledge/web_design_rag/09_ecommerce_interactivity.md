# E-Commerce Interactive Controls: Filter, Search, Cart Drawer & Quick-View

## 1. Live Category Filter Pills & Instant Search
- Maintain a `PRODUCTS` JS array (`id`, `name`, `category`, `price`, `oldPrice`, `rating`, `stock`, `badge`, `image`, `colors`, `specs`).
- Filter pills (`All`, `Audio`, `Wearables`, `Workstation`, `Photography`) toggle active cyan styling and re-render the grid with staggered fade-in animation (`style="animation-delay: ${i * 60}ms"`).
- Instant search `<input>` filters by product name or category on `input` event.

## 2. Slide-Over Animated Shopping Cart Drawer
- Fixed right-side drawer (`fixed inset-y-0 right-0 w-full max-w-md bg-slate-950/95 backdrop-blur-2xl border-l border-white/15 transform translate-x-full transition-transform duration-300 z-50`) paired with a clickable dark backdrop (`bg-black/60 backdrop-blur-sm`).
- Clicking **"Add to Cart"** on any card or table row:
  1. Adds or increments the item in `cart` state.
  2. Animates the navbar cart count badge (`scale-125` bounce).
  3. Updates the Cart Drawer item list with `-` / `+` quantity buttons, remove button, live **Subtotal**, **Free Shipping progress bar**, and **Total**.
  4. Shows a floating bottom-right toast (`"Added to cart!"`).

## 3. Clean JS Variable Hygiene
- Never shadow DOM element variables with numeric variables (e.g., use `subtotalEl` for DOM element and `subtotalVal` for number).
- Initialize `initParallax()`, `initScrollReveal()`, `renderProducts()`, and `renderCart()` inside `DOMContentLoaded`.
