# `.algo` Blueprint & Save File Specification (v1)

## Design Goal
A `.algo` file is the single source of truth for a project. It is short enough to read
at a glance, stores learned weights inline, and tells Algorisim which visual stage to
extrapolate automatically. Saving after training rewrites the exact same lines with
updated weights.

## Canonical Example (`presets/02_xor_mlp.algo`)
```text
# XOR Neural Network — one line per neuron
view 2d_classifier
dataset xor

in x1, x2
node h1 = relu | x1[0.70] x2[-0.40] | bias 0.20
node h2 = relu | x1[-0.50] x2[0.80] | bias -0.10
node out = sigmoid | h1[0.90] h2[0.60] | bias -0.30

loss bce(out, target)
opt adam(lr=0.05)
query x1, x2 -> out
```

## Line-by-Line Grammar (Strict, No Ambiguity)
Blank lines and lines starting with `#` are ignored (comments preserved on top if desired).
Optional manual position suffix `@(x,y)` may appear at the end of any `in`, `node`, `param`,
`op`, or `loss` line; if omitted, the auto-layout engine places nodes left-to-right by
topological depth.

1. **View Directive (required, 1 per file)**
   `view <view_type>`
   Supported `<view_type>` values:
   - `regression_1d`  : 1D scatter plot + fitted curve
   - `2d_classifier`  : 2D point painter + live decision-boundary heatmap
   - `cluster_2d`     : 2D point cloud + live moving centroids
   - `grid_8x8`       : 8x8 drawable pixel pad + filter/class bars
   - `text_agent`     : Prompt/reply box + next-token probability bars + attention map
   - `rl_maze`        : Interactive gridworld + policy arrows + reward chart
   - `scalar_trace`   : Fallback live sparkline + table view

2. **Dataset / Environment Directive (optional)**
   `dataset <name>`  (e.g. `line`, `xor`, `blobs`, `spiral`, `digits_8x8`, `tiny_chat`, `maze_5x5`)

2b. **Optional Feature Scaling & Real-World Units (Milestone 5.5)**
   `scale <id> zscore(mean=<float>, std=<float>) unit="<label>"`
   - Applied transparently on input pins (normalize) and output/target pins (denormalize).
   - Preserved on save so a CSV-trained `.algo` file can be reopened later and queried in real
     units (`$k`, `years`, `%`) even without re-uploading the original CSV.

3. **Inputs**
   `in <name1>, <name2>, ...`
   Or typed/shaped inputs (for M7/M8):
   `in <name> [dim0, dim1]`

4. **Neuron Shorthand Line (Tier 1–6 Glass-Box Neuron)**
   `node <id> = <act> | <src1>[<w1>] <src2>[<w2>] ... | bias <b>`
   - `<act>` is one of: `linear`, `relu`, `sigmoid`, `tanh`, `gelu`
   - `<w>` and `<b>` are float literals (or `rand` on initial load, materialized to floats on save)
   - Optional `frozen` keyword after `bias <b>` locks parameters during training (for LoRA/ablation)
   - Internal lowering: expands transparently into inspectable weighted sum + bias + activation,
     while displaying as ONE clean neuron symbol on the canvas whose equation trace reads:
     `h1 = relu(0.70*x1 + -0.40*x2 + 0.20) = relu(0.90) = 0.90`

5. **Atomic Primitive Lines (Logisim-Style Building Blocks — M6/M7/M8)**
   `param <id> [<shape>] = [<f0>, <f1>, ...]`  (or `= rand(seed=42)`)
   `const <id> = <number>`
   `memory <id> [<shape>]`
   `op <id> = <op_kind>(<arg1>, <arg2>, ...)`
   Supported `<op_kind>`: `add`, `sub`, `mul`, `div`, `matmul`, `relu`, `sigmoid`, `tanh`,
   `gelu`, `square`, `sqrt`, `sum`, `mean`, `max`, `softmax`, `dist_l2`, `cosine`,
   `compare_lt`, `argmax`, `topk`, `gather`, `window_3x3`, `mux`, `noise`, `quantize`

6. **Loss, Optimizer & Agent Query**
   `loss <mse|bce|ce>(<pred_id>, target)`
   `opt <sgd|momentum|adam|none>(lr=<float>)`
   `query <in1>, <in2> -> <out1>`

## Serialization Rules (Round-Trip Guarantee)
- Format all floats to 4 decimal places (`0.7000` or trimmed `0.70`), rejecting `NaN`/`Infinity`.
- Serializing a trained graph MUST preserve `view`, `dataset`, `in`, node order, `loss`, `opt`,
  and `query`, updating ONLY the numeric parameter values in place.
- Parsing errors MUST return `{ line: number, column: number, message: string }` so the UI
  highlights the exact offending line without crashing.
