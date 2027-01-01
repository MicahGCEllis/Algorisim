# Algorisim — Workspace Rules

## Vision
Algorisim is a glass-box visual Machine Learning simulator inspired by Logisim.
Every wire carries visible math forward and gradients backward. Zero black boxes.

## Tech Stack & Architecture
- Frontend & Build: TypeScript, React, Vite, HTML5 Canvas/SVG, Vitest.
- Strict separation: `src/engine/` must be pure TypeScript with ZERO React or DOM imports,
  and all engine logic must be covered by deterministic `vitest` unit tests.
- Save Format: All models and presets use the compact, line-oriented `.algo` DSL
  (one node per line with weights, bias, activation, plus a `view` header that extrapolates
  the visual stage automatically).
- UI Policy: Crisp fixed 3-pane studio layout (Left: Primitives & `.algo` editor,
  Center: Dot-grid schematic canvas with orthogonal wires, Right: Extrapolated View,
  Step Math Inspector & Agent Query). No overlapping floating window clutter.

## Workflow Rules
- Work strictly one milestone at a time.
- Present an Implementation Plan before editing code.
- Verify every differentiable primitive with finite-difference gradient tests in Vitest.
- When starting a preview server, launch Vite on `127.0.0.1:5173` so the Antigravity
  web preview card appears.
