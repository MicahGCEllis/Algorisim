# Algorisim — Agent Operating Rules

## Project Identity
Algorisim is a glass-box visual Machine Learning simulator inspired by Logisim.
Users wire atomic math blocks, write ultra-simple `.algo` blueprints or short scripts,
step forward/backward one node at a time to watch exact arithmetic and gradients flow
across wires, and query their trained model interactively. Zero black boxes.

## Fixed Tech Stack
- Runtime/UI: TypeScript (strict mode), React 19, Vite, Tailwind CSS (or clean CSS modules), HTML5 Canvas/SVG.
- Testing: Vitest (`npm test`) + TypeScript typecheck (`npx tsc --noEmit`) + production build (`npm run build`).
- Zero heavy graph libraries: Do NOT install React Flow, Cytoscape, D3, or TensorFlow.js.
  Build the schematic canvas directly on HTML5 Canvas/SVG and the math engine in pure TypeScript `Float32Array`.

## Hard Architecture Boundaries
1. `src/engine/` MUST have ZERO imports from `react`, `react-dom`, or browser DOM (`window`, `document`).
2. `src/algo/` (`.algo` parser, serializer, script interpreter, auto-layout) MUST have ZERO React/DOM imports.
3. `src/ui/` contains all React components, Canvas schematic rendering, and extrapolated stage views.
4. Every differentiable op in `src/engine/` MUST have a finite-difference gradient unit test in `tests/`.
5. Every `.algo` preset in `presets/` MUST pass parse -> train -> serialize -> re-parse round-trip tests.
6. `src/engine/` and `src/algo/` MUST remain pure TypeScript with ZERO Tauri (`@tauri-apps/*`), React, or DOM imports. All desktop-only bridges live strictly in `src/platform/` and `src-tauri/`.


## Non-Negotiable UI Rules
- Layout: Fixed, responsive 3-pane studio filling `100vw x 100vh` (`overflow: hidden`):
  - Top Bar (44px): Tool toggle (`Poke [1]` / `Edit [2]`), Transport (`Play`, `Step Node`, `Step Back`, `Step Epoch`, `Reset`), Speed, Epoch/Loss readout, Theme toggle (Logisim Light default / Dark).
  - Left Pane (270px): Tabbed **Blocks** (atomic primitives + chips) and **Code / .algo** (live two-way text editor).
  - Center Pane (flex-1): Dot-grid schematic canvas with compact procedural symbols, 90° orthogonal wires, animated forward value labels, backward `∇` gradient glow, and inline equation bubble on the active node.
  - Right Pane (340px): Auto-extrapolated **Stage View** (driven by `view ...` in `.algo`), **Step Math Inspector**, and **Query Agent** I/O bar.
- NEVER create overlapping draggable/floating sub-windows.
- NEVER use `alert()`, `prompt()`, or unstyled browser defaults.

## Turn Discipline (Read Carefully)
- Work on ONLY ONE milestone from `docs/MILESTONES.md` per session.
- Always read `docs/ENGINE_SPEC.md`, `docs/ALGO_SPEC.md`, and `docs/MILESTONES.md` before planning.
- Keep diffs small and focused; do not refactor untouched modules.
- Before declaring a milestone complete, ALWAYS run and report:
  1. `npx tsc --noEmit`
  2. `npm test`
  3. `npm run build`
- When starting a live preview for the user, run: `npm run dev -- --host 127.0.0.1 --port 5173`

## Exact Directory Layout
Algorisim/
  AGENTS.md
  docs/
    ALGO_SPEC.md
    ENGINE_SPEC.md
    MILESTONES.md
  presets/
    01_linear_regression.algo
    02_xor_mlp.algo
    ...
  src/
    engine/        # Pure TS math, tensors, ops, graph, micro-step tracer, optimizers
    algo/          # .algo DSL parser, serializer, auto-layout, script interpreter
    datasets/      # Built-in toy datasets (line, xor, circle, spiral, 8x8 digits, tiny text, maze)
    ui/
      canvas/      # Schematic renderer, orthogonal wire router, symbol glyphs
      views/       # Auto-extrapolated stage views (2d_classifier, regression_1d, text_agent, etc.)
      panels/      # TopBar, LeftPalette, AlgoEditor, RightInspector, QueryBar
  tests/           # Vitest unit & gradient verification suites
