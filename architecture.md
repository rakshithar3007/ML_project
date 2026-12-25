# Architecture & Design — E-Waste Vision

## Design direction
**Movement:** Cinematic sustainability technology, combining the precision of an AI research instrument with the atmospheric depth of a premium climate-tech product.

**Core principles:** (1) Make circular transformation visible. (2) Use restrained, purposeful motion to imply intelligence and orbital energy. (3) Keep every claim understandable and every CTA integration-ready. (4) Maintain clarity and accessibility across screen sizes and motion preferences.

**Color philosophy:** Deep navy-green and forest tones create a quiet observatory for the planet; emerald signals the active intelligence layer; lime is a small, ownable energy accent; warm ivory gives editorial content a human, tactile counterpoint. Palette anchors: #0B3D2E, #10B981, #A3E635, #071A17, #FFFFFF.

**Layout paradigm:** A full-viewport cinematic opening with asymmetrical text/art composition, followed by editorial split-story sections and a horizontal classification journey. Spacious max-width rails and precise alignment replace generic centered card grids.

**Signature elements:** Thin orbital rings and tracking marks; device silhouettes suspended on independent CSS 3D planes; a lime scanline/recognition bracket motif.

**Interaction philosophy:** Smooth anchor jumps, clear hover/focus states, mobile menu semantics, modest pointer-linked depth on fine pointers, and a complete reduced-motion/static fallback. No simulated product inference or backend behavior.

**Animation:** Slow CSS orbit and float with layered transform offsets; brief reveal-on-scroll via IntersectionObserver; respect `prefers-reduced-motion`. Hero static composition is present immediately and is never gated on asset/network/WebGL loading.

**Typography:** Manrope for expressive geometric display text and Inter for interface/body text, with local system fallbacks. Oversized compact headings; readable 16–18px body copy and comfortable line length.

**Brand essence:** An accessible computer-vision lens for identifying electronics and supporting responsible recycling; precise, optimistic, grounded.

**Brand voice:** Direct, informed, future-facing. Examples: “Every device has a next life.” “See the signal inside the surplus.”

**Wordmark & logo:** Custom inline circular-arrow/E circuit emblem with a small lime node, paired with tracked uppercase E-WASTE VISION wordmark.

**Signature brand color:** Electric leaf #A3E635, used sparingly as the recognition signal.

## Architecture
- Existing React 19 + TypeScript + Vite static frontend; no server, database, authentication, or ML inference.
- Single landing route in `client/src/pages/Home.tsx`; styles in `client/src/index.css`; decorative vector artwork as inline SVG/CSS, custom hero artwork in `client/public/images/` if returned by asset generation.
- Use already-installed `framer-motion` only for modest viewport reveal where appropriate; use CSS for ambient loops, avoiding additional packages and heavyweight WebGL.
- `public/manus-routes.json` declares the stable `/` landing page route.
- Preview uses the initialized static `pnpm dev:static` command on port 3000.
