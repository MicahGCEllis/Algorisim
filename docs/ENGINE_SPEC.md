# Glass-Box Engine Specification (`src/engine/`)

## Core Data Types
```ts
export type Shape = readonly number[]; // [] = scalar, [N] = vector, [M, N] = matrix

export interface Tensor {
  readonly shape: Shape;
  readonly data: Float32Array;
  readonly grad: Float32Array;
}

export type ActivationKind = 'linear' | 'relu' | 'sigmoid' | 'tanh' | 'gelu';
export type LossKind = 'mse' | 'bce' | 'ce';
export type OptimizerKind = 'sgd' | 'momentum' | 'adam' | 'none';

export interface StepTrace {
  nodeId: string;
  phase: 'forward' | 'backward';
  formulaSymbolic: string;    // e.g. "relu(w0*x1 + w1*x2 + b)"
  formulaSubstituted: string; // e.g. "relu(0.70*1.00 + -0.40*0.00 + 0.20)"
  preActivation?: number;
  outputSummary: string;      // e.g. "0.9000" or "[0.90, 0.12]"
  gradSummary?: string;       // e.g. "dL/dout=0.14, dL/dw0=0.14, dL/db=0.14"
  hasNaN: boolean;
}
```

## Exact Forward & Backward Formulas (Do Not Deviate)
All backward functions MUST **accumulate** (`+=`) into input/param `grad` arrays after `zeroGrad()`.

1. **Neuron (`y = act(z)` where `z = b + sum_i(w_i * x_i)`)**
   - Forward: compute `z`, then `y = act(z)`.
   - Backward given `dL/dy`:
     - `dL/dz = dL/dy * act'(z)`
     - `dL/dw_i += dL/dz * x_i`
     - `dL/dx_i += dL/dz * w_i`
     - `dL/db   += dL/dz`

2. **Activations & Exact Derivatives**
   - `linear`:  `y = z`, `dy/dz = 1`
   - `relu`:    `y = max(0, z)`, `dy/dz = z > 0 ? 1 : 0`
   - `sigmoid`: `y = 1 / (1 + exp(-clamp(z, -40, 40)))`, `dy/dz = y * (1 - y)`
   - `tanh`:    `y = Math.tanh(z)`, `dy/dz = 1 - y * y`
   - `gelu`:    `u = 0.79788456 * (z + 0.044715 * z^3)`, `t = tanh(u)`,
                `y = 0.5 * z * (1 + t)`,
                `dy/dz = 0.5 * (1 + t) + 0.5 * z * (1 - t^2) * 0.79788456 * (1 + 3 * 0.044715 * z^2)`

3. **Losses (Scalar Output)**
   - `mse(y, t)`: `L = mean((y - t)^2)`, `dL/dy_i += (2 / N) * (y_i - t_i)`
   - `bce(p, t)`: clamp `pc = clamp(p, 1e-6, 1 - 1e-6)`,
                  `L = -(t * log(pc) + (1 - t) * log(1 - pc))`,
                  `dL/dp += (pc - t) / (pc * (1 - pc))`
   - `ce(logits, t)`: numerically stable log-softmax over last axis,
                      `L = -sum(t_i * log_softmax(logits)_i)`,
                      `dL/dlogits_i += softmax(logits)_i - t_i`

4. **MatMul (`Y = A @ B`, shapes `[M, K] @ [K, N] -> [M, N]`)**
   - `dA += dY @ B^T`
   - `dB += A^T @ dY`

## Micro-Step Execution Contract
`GraphRunner` exposes:
- `resetMicroStep(sample)` — loads inputs & target, zeroes grads, sets cursor to index 0 (forward).
- `stepNextNode(): StepTrace | null` — executes ONE node in topological order, updates its wire
  values, pushes a `StepTrace`, and advances the cursor. After the last node (Loss), switches phase
  to `'backward'` and steps in reverse topological order (`stepPrevGrad()`).
- `applyOptimizerStep()` — updates all non-frozen params using SGD/Momentum/Adam (with L2 grad
  clipping at norm 5.0 to prevent accidental blowups), incrementing `stepCount`.
- `trainEpoch(samples)` — runs full forward + backward + optimizer across the dataset and returns
  `{ avgLoss, accuracy }`.

## Gradient Verification Rule
Every differentiable op and neuron test MUST verify analytical gradients against central finite
differences `(f(x + eps) - f(x - eps)) / (2 * eps)` with `eps = 1e-3`, asserting error `< 2e-3`.
