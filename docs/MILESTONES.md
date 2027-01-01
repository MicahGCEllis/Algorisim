# Algorisim — 8-Milestone Incremental Build Guide

Run ONE milestone per Antigravity session. Start every milestone by pasting its exact
`/plan` prompt. Never move to the next milestone until `npx tsc --noEmit`, `npm test`,
and `npm run build` all pass with zero errors.

---

## Milestone 1: Pure TS Glass-Box Engine + Micro-Step Tracer
**Files to create:** `package.json`, `tsconfig.json`, `vite.config.ts`, `src/engine/tensor.ts`,
`src/engine/ops.ts`, `src/engine/graph.ts`, `src/engine/optimizer.ts`, `tests/engine.test.ts`.
**Exit gate:** Finite-difference gradient check passes for every op; XOR 2-2-1 network reaches
`< 0.05` BCE loss in <= 400 Adam steps; `stepNextNode()` produces exact substituted equation strings.

**Prompt to paste:**
> /plan Milestone 1 from `docs/MILESTONES.md`. Read `AGENTS.md`, `docs/ENGINE_SPEC.md`, and
> `docs/ALGO_SPEC.md` first. Scaffold Vite + React + TypeScript + Vitest and implement the pure
> TypeScript `src/engine/` with zero React/DOM imports plus `tests/engine.test.ts`.

---

## Milestone 2: `.algo` Parser, Serializer, Auto-Layout & Built-In Presets
**Files to create:** `src/algo/parser.ts`, `src/algo/serializer.ts`, `src/algo/layout.ts`,
`src/datasets/toyDatasets.ts`, `presets/01_linear_regression.algo`, `presets/02_xor_mlp.algo`,
`tests/algo.test.ts`.
**Exit gate:** Parser returns structured line/column errors on bad syntax; both presets parse,
train, serialize updated weights, re-parse identically, and compute non-overlapping column `(x, y)` positions.

**Prompt to paste:**
> /plan Milestone 2 from `docs/MILESTONES.md`. Read `docs/ALGO_SPEC.md`. Build `src/algo/`
> (parser, serializer, deterministic topological auto-layout), `src/datasets/toyDatasets.ts`
> (line, xor, blobs, spiral), and the first two `.algo` presets with full Vitest round-trip tests.

---

## Milestone 3: Clean 3-Pane Studio UI & Logisim-Style Vector Canvas
**Files to create:** `src/App.tsx`, `src/ui/panels/TopBar.tsx`, `src/ui/panels/LeftPane.tsx`,
`src/ui/panels/RightPane.tsx`, `src/ui/canvas/SchematicCanvas.tsx`, `src/ui/canvas/wireRouter.ts`.
**Exit gate:** Fixed 3-pane studio fits `100vw x 100vh` with zero floating windows or clipping;
dot-grid Light Logisim canvas (with Dark toggle) renders all nodes from `.algo`, draws 90°
orthogonal color-coded wires, supports Poke (click inputs) & Edit (drag nodes, connect/delete wires),
and two-way syncs with the `.algo` text editor. Live Vite preview verified on `127.0.0.1:5173`.

**Prompt to paste:**
> /plan Milestone 3 from `docs/MILESTONES.md`. Read `AGENTS.md` UI rules carefully. Build the
> fixed 3-pane studio UI, Logisim-style dot-grid HTML5 Canvas/SVG schematic with orthogonal wires,
> Poke/Edit tools, and live two-way `.algo` editor. Start the Vite dev server on 127.0.0.1:5173
> for live preview.

---

## Milestone 4: Live Math Flow, Micro-Stepping & Animated Gradient Waves
**Files to update/create:** `src/ui/canvas/SchematicCanvas.tsx`, `src/ui/panels/StepInspector.tsx`.
**Exit gate:** Clicking `Step Node` highlights the active node, draws a crisp floating equation
callout (`h1 = relu(0.70*1.00 + -0.40*0.00 + 0.20) = 0.90`), animates forward value pulses left->right
and backward `∇` gradient pulses right->left (fading on vanishing grads, flashing red on NaN),
and updates `.algo` weights live as epochs run.

**Prompt to paste:**
> /plan Milestone 4 from `docs/MILESTONES.md`. Wire micro-step execution (`Step Node`,
> `Step Back`, `Play`, `Pause`, `Reset`) into `TopBar`, `SchematicCanvas`, and `StepInspector`
> with animated forward/gradient wire pulses and live substituted equation callouts.

---

## Milestone 5: Auto-Extrapolated Views & Interactive Agent Query Bar
**Files to create:** `src/ui/views/ViewRegistry.tsx`, `src/ui/views/Classifier2DView.tsx`,
`src/ui/views/Regression1DView.tsx`, `src/ui/panels/QueryBar.tsx`.
**Exit gate:** Switching between `01_linear_regression.algo` and `02_xor_mlp.algo` automatically
switches the Right Pane stage based on `view ...`. Users can click to paint new 2D points, watch
the decision boundary update live during training, and type custom inputs into the **Query Agent**
bar to watch the signal ripple node-by-node to the predicted output.

**Prompt to paste:**
> /plan Milestone 5 from `docs/MILESTONES.md`. Implement the auto-extrapolated view registry
> (`regression_1d` and `2d_classifier` with interactive point painting + loss sparkline) and
> the interactive `QueryBar` that feeds user inputs into the graph and traces the output live.

---

## Milestone 6: Code-to-Graph Interpreter & Subcircuit Chips
**Files to create:** `src/algo/interpreter.ts`, `src/engine/subcircuit.ts`, `tests/interpreter.test.ts`.
**Exit gate:** Users can write short scripts with variables, `for` loops (e.g. generating a
4-neuron hidden layer), and `def` functions that compile into reusable Subcircuit Chips on the
canvas. Double-clicking any chip drills inside to inspect its internal step-by-step math.

**Prompt to paste:**
> /plan Milestone 6 from `docs/MILESTONES.md`. Build the sandboxed Code-to-Graph interpreter
> (`src/algo/interpreter.ts`) supporting variables, `for` loops, and `def` subcircuit chips,
> plus double-click drill-down on the canvas and Vitest coverage.

---

## Milestone 7: Classical & Unsupervised ML Primitives + Presets
**Files to add:** Engine ops `dist_l2`, `cosine`, `compare_lt`, `argmax`, `topk`, `mux`, `memory`;
`src/ui/views/Cluster2DView.tsx`; presets `03_logistic_regression.algo`, `04_knn.algo`,
`05_decision_tree.algo`, `06_kmeans_clustering.algo`, `07_pca.algo`; `tests/classical_ml.test.ts`.
**Exit gate:** All 5 classical/unsupervised `.algo` presets load their extrapolated views,
run step-by-step with zero black boxes, and pass headless Vitest checks.

**Prompt to paste:**
> /plan Milestone 7 from `docs/MILESTONES.md`. Add non-gradient primitives (`dist_l2`, `cosine`,
> `compare_lt`, `argmax`, `topk`, `mux`, `memory`), the `cluster_2d` view, and the 5 classical/
> unsupervised `.algo` presets with Vitest verification.

---

## Milestone 8: Deep Learning, Vision (8x8 CNN), Sequence/Attention Agent & RL
**Files to add:** Engine ops `matmul`, `softmax`, `gather`, `window_3x3`, `noise`, `quantize`,
`state_latch`; views `grid_8x8`, `text_agent`, `rl_maze`; presets `08_cnn_8x8.algo`,
`09_tiny_attention_agent.algo`, `10_rl_maze_agent.algo`, `11_lora_quantize.algo`;
`tests/deep_ml.test.ts`.
**Exit gate:** Draw on the 8x8 pad to see filter activations, chat with the tiny attention agent
in the Query bar while inspecting live causal attention weights, and watch the RL agent learn
the maze policy live. All Vitest suites and `npm run build` pass cleanly.

**Prompt to paste:**
> /plan Milestone 8 from `docs/MILESTONES.md`. Add tensor/sequence/RL primitives, the `grid_8x8`,
> `text_agent`, and `rl_maze` views, and presets 08–11 with full Vitest gradient and behavioral tests.
