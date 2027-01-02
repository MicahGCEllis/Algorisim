import {
  type Tensor,
  assertSameShape,
  clamp,
  formatShape,
} from './tensor';

export type ActivationKind = 'linear' | 'relu' | 'sigmoid' | 'tanh' | 'gelu';
export type LossKind = 'mse' | 'bce' | 'ce';
export type OptimizerKind = 'sgd' | 'momentum' | 'adam' | 'none';
export type AtomicOpKind =
  | 'add'
  | 'sub'
  | 'mul'
  | 'div'
  | 'matmul'
  | 'square'
  | 'sqrt'
  | 'sum'
  | 'mean'
  | ActivationKind;

const GELU_SQRT_2_OVER_PI = 0.79788456;
const GELU_CUBIC_COEFF = 0.044715;
const BCE_EPS = 1e-6;

export function isActivationKind(kind: AtomicOpKind): kind is ActivationKind {
  return (
    kind === 'linear' ||
    kind === 'relu' ||
    kind === 'sigmoid' ||
    kind === 'tanh' ||
    kind === 'gelu'
  );
}

export function activate(kind: ActivationKind, z: number): number {
  switch (kind) {
    case 'linear':
      return z;
    case 'relu':
      return z > 0 ? z : 0;
    case 'sigmoid':
      return 1 / (1 + Math.exp(-clamp(z, -40, 40)));
    case 'tanh':
      return Math.tanh(z);
    case 'gelu': {
      const u = GELU_SQRT_2_OVER_PI * (z + GELU_CUBIC_COEFF * z * z * z);
      const t = Math.tanh(u);
      return 0.5 * z * (1 + t);
    }
  }
}

export function activateDerivative(kind: ActivationKind, z: number): number {
  switch (kind) {
    case 'linear':
      return 1;
    case 'relu':
      return z > 0 ? 1 : 0;
    case 'sigmoid': {
      const y = activate('sigmoid', z);
      return y * (1 - y);
    }
    case 'tanh': {
      const y = Math.tanh(z);
      return 1 - y * y;
    }
    case 'gelu': {
      const z2 = z * z;
      const u = GELU_SQRT_2_OVER_PI * (z + GELU_CUBIC_COEFF * z * z2);
      const t = Math.tanh(u);
      return (
        0.5 * (1 + t) +
        0.5 * z * (1 - t * t) * GELU_SQRT_2_OVER_PI * (1 + 3 * GELU_CUBIC_COEFF * z2)
      );
    }
  }
}

export function activationForward(kind: ActivationKind, input: Tensor, out: Tensor): void {
  assertSameShape(input.shape, out.shape, `activation(${kind}) forward`);
  for (let i = 0; i < input.data.length; i++) {
    out.data[i] = activate(kind, input.data[i]);
  }
}

export function activationBackward(kind: ActivationKind, input: Tensor, out: Tensor): void {
  assertSameShape(input.shape, out.shape, `activation(${kind}) backward`);
  for (let i = 0; i < input.data.length; i++) {
    input.grad[i] += out.grad[i] * activateDerivative(kind, input.data[i]);
  }
}

function assertScalar(t: Tensor, context: string): void {
  if (t.data.length !== 1) {
    throw new Error(`${context}: expected scalar tensor, got shape ${formatShape(t.shape)}`);
  }
}

/**
 * Forward pass for a single glass-box neuron: y = act(b + sum_i(w_i * x_i)).
 * Returns pre-activation z so backward can evaluate exact act'(z).
 */
export function neuronForward(
  inputs: readonly Tensor[],
  weights: readonly Tensor[],
  bias: Tensor,
  activation: ActivationKind,
  out: Tensor,
): number {
  if (inputs.length !== weights.length) {
    throw new Error(
      `neuron forward: inputs count (${inputs.length}) must match weights count (${weights.length})`,
    );
  }
  assertScalar(bias, 'neuron forward bias');
  assertScalar(out, 'neuron forward out');

  let z = bias.data[0];
  for (let i = 0; i < inputs.length; i++) {
    assertScalar(inputs[i], `neuron forward input[${i}]`);
    assertScalar(weights[i], `neuron forward weight[${i}]`);
    z += weights[i].data[0] * inputs[i].data[0];
  }
  out.data[0] = activate(activation, z);
  return z;
}

/** Accumulates exact neuron gradients into inputs, weights, and bias. */
export function neuronBackward(
  inputs: readonly Tensor[],
  weights: readonly Tensor[],
  bias: Tensor,
  activation: ActivationKind,
  preActivation: number,
  out: Tensor,
): void {
  if (inputs.length !== weights.length) {
    throw new Error(
      `neuron backward: inputs count (${inputs.length}) must match weights count (${weights.length})`,
    );
  }
  assertScalar(bias, 'neuron backward bias');
  assertScalar(out, 'neuron backward out');

  const dLdz = out.grad[0] * activateDerivative(activation, preActivation);
  for (let i = 0; i < inputs.length; i++) {
    weights[i].grad[0] += dLdz * inputs[i].data[0];
    inputs[i].grad[0] += dLdz * weights[i].data[0];
  }
  bias.grad[0] += dLdz;
}

export function mseForward(pred: Tensor, target: Tensor, out: Tensor): number {
  assertSameShape(pred.shape, target.shape, 'mse forward');
  assertScalar(out, 'mse forward out');
  const n = pred.data.length;
  if (n === 0) throw new Error('mse forward: empty tensor');
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const diff = pred.data[i] - target.data[i];
    sumSq += diff * diff;
  }
  const loss = sumSq / n;
  out.data[0] = loss;
  return loss;
}

export function mseBackward(pred: Tensor, target: Tensor, out: Tensor): void {
  assertSameShape(pred.shape, target.shape, 'mse backward');
  assertScalar(out, 'mse backward out');
  const n = pred.data.length;
  const scale = (2 / n) * out.grad[0];
  for (let i = 0; i < n; i++) {
    pred.grad[i] += scale * (pred.data[i] - target.data[i]);
  }
}

export function bceForward(pred: Tensor, target: Tensor, out: Tensor): number {
  assertSameShape(pred.shape, target.shape, 'bce forward');
  assertScalar(out, 'bce forward out');
  const n = pred.data.length;
  if (n === 0) throw new Error('bce forward: empty tensor');
  let total = 0;
  for (let i = 0; i < n; i++) {
    const pc = clamp(pred.data[i], BCE_EPS, 1 - BCE_EPS);
    const t = target.data[i];
    total += -(t * Math.log(pc) + (1 - t) * Math.log(1 - pc));
  }
  const loss = total / n;
  out.data[0] = loss;
  return loss;
}

export function bceBackward(pred: Tensor, target: Tensor, out: Tensor): void {
  assertSameShape(pred.shape, target.shape, 'bce backward');
  assertScalar(out, 'bce backward out');
  const n = pred.data.length;
  const scale = out.grad[0] / n;
  for (let i = 0; i < n; i++) {
    const pc = clamp(pred.data[i], BCE_EPS, 1 - BCE_EPS);
    const t = target.data[i];
    pred.grad[i] += scale * ((pc - t) / (pc * (1 - pc)));
  }
}

function getCrossEntropyDims(pred: Tensor, target: Tensor, context: string): [number, number] {
  assertSameShape(pred.shape, target.shape, context);
  if (pred.shape.length === 1) {
    if (pred.shape[0] === 0) throw new Error(`${context}: empty class dimension`);
    return [1, pred.shape[0]];
  }
  if (pred.shape.length === 2) {
    if (pred.shape[0] === 0 || pred.shape[1] === 0) {
      throw new Error(`${context}: empty dimension ${formatShape(pred.shape)}`);
    }
    return [pred.shape[0], pred.shape[1]];
  }
  throw new Error(`${context}: expected 1D [C] or 2D [M, C] logits, got ${formatShape(pred.shape)}`);
}

export function ceForward(logits: Tensor, target: Tensor, out: Tensor): number {
  const [rows, cols] = getCrossEntropyDims(logits, target, 'ce forward');
  assertScalar(out, 'ce forward out');
  let total = 0;
  for (let r = 0; r < rows; r++) {
    const offset = r * cols;
    let maxLogit = -Infinity;
    for (let c = 0; c < cols; c++) {
      const v = logits.data[offset + c];
      if (v > maxLogit) maxLogit = v;
    }
    let sumExp = 0;
    for (let c = 0; c < cols; c++) {
      sumExp += Math.exp(logits.data[offset + c] - maxLogit);
    }
    const logSumExp = maxLogit + Math.log(sumExp);
    for (let c = 0; c < cols; c++) {
      total += -target.data[offset + c] * (logits.data[offset + c] - logSumExp);
    }
  }
  const loss = total / rows;
  out.data[0] = loss;
  return loss;
}

export function ceBackward(logits: Tensor, target: Tensor, out: Tensor): void {
  const [rows, cols] = getCrossEntropyDims(logits, target, 'ce backward');
  assertScalar(out, 'ce backward out');
  const scale = out.grad[0] / rows;
  for (let r = 0; r < rows; r++) {
    const offset = r * cols;
    let maxLogit = -Infinity;
    for (let c = 0; c < cols; c++) {
      const v = logits.data[offset + c];
      if (v > maxLogit) maxLogit = v;
    }
    let sumExp = 0;
    for (let c = 0; c < cols; c++) {
      sumExp += Math.exp(logits.data[offset + c] - maxLogit);
    }
    const logSumExp = maxLogit + Math.log(sumExp);
    for (let c = 0; c < cols; c++) {
      const prob = Math.exp(logits.data[offset + c] - logSumExp);
      logits.grad[offset + c] += scale * (prob - target.data[offset + c]);
    }
  }
}

export function lossForward(kind: LossKind, pred: Tensor, target: Tensor, out: Tensor): number {
  switch (kind) {
    case 'mse':
      return mseForward(pred, target, out);
    case 'bce':
      return bceForward(pred, target, out);
    case 'ce':
      return ceForward(pred, target, out);
  }
}

export function lossBackward(kind: LossKind, pred: Tensor, target: Tensor, out: Tensor): void {
  switch (kind) {
    case 'mse':
      mseBackward(pred, target, out);
      break;
    case 'bce':
      bceBackward(pred, target, out);
      break;
    case 'ce':
      ceBackward(pred, target, out);
      break;
  }
}

function getMatmulDims(a: Tensor, b: Tensor, out: Tensor, context: string): [number, number, number] {
  if (a.shape.length !== 2 || b.shape.length !== 2) {
    throw new Error(
      `${context}: expected 2D matrices, got ${formatShape(a.shape)} and ${formatShape(b.shape)}`,
    );
  }
  const [m, k] = a.shape;
  const [k2, n] = b.shape;
  if (k !== k2) {
    throw new Error(
      `${context}: inner dimensions must match, got ${formatShape(a.shape)} @ ${formatShape(b.shape)}`,
    );
  }
  assertSameShape(out.shape, [m, n], `${context} out`);
  return [m, k, n];
}

export function matmulForward(a: Tensor, b: Tensor, out: Tensor): void {
  const [m, k, n] = getMatmulDims(a, b, out, 'matmul forward');
  for (let i = 0; i < m; i++) {
    const aRow = i * k;
    const oRow = i * n;
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let p = 0; p < k; p++) {
        sum += a.data[aRow + p] * b.data[p * n + j];
      }
      out.data[oRow + j] = sum;
    }
  }
}

export function matmulBackward(a: Tensor, b: Tensor, out: Tensor): void {
  const [m, k, n] = getMatmulDims(a, b, out, 'matmul backward');
  // dA += dY @ B^T
  for (let i = 0; i < m; i++) {
    const aRow = i * k;
    const oRow = i * n;
    for (let p = 0; p < k; p++) {
      const bRow = p * n;
      let sum = 0;
      for (let j = 0; j < n; j++) {
        sum += out.grad[oRow + j] * b.data[bRow + j];
      }
      a.grad[aRow + p] += sum;
    }
  }
  // dB += A^T @ dY
  for (let p = 0; p < k; p++) {
    const bRow = p * n;
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let i = 0; i < m; i++) {
        sum += a.data[i * k + p] * out.grad[i * n + j];
      }
      b.grad[bRow + j] += sum;
    }
  }
}

export function addForward(a: Tensor, b: Tensor, out: Tensor): void {
  assertSameShape(a.shape, b.shape, 'add forward');
  assertSameShape(a.shape, out.shape, 'add forward out');
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] + b.data[i];
}

export function addBackward(a: Tensor, b: Tensor, out: Tensor): void {
  assertSameShape(a.shape, b.shape, 'add backward');
  assertSameShape(a.shape, out.shape, 'add backward out');
  for (let i = 0; i < out.grad.length; i++) {
    a.grad[i] += out.grad[i];
    b.grad[i] += out.grad[i];
  }
}

export function subForward(a: Tensor, b: Tensor, out: Tensor): void {
  assertSameShape(a.shape, b.shape, 'sub forward');
  assertSameShape(a.shape, out.shape, 'sub forward out');
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] - b.data[i];
}

export function subBackward(a: Tensor, b: Tensor, out: Tensor): void {
  assertSameShape(a.shape, b.shape, 'sub backward');
  assertSameShape(a.shape, out.shape, 'sub backward out');
  for (let i = 0; i < out.grad.length; i++) {
    a.grad[i] += out.grad[i];
    b.grad[i] -= out.grad[i];
  }
}

export function mulForward(a: Tensor, b: Tensor, out: Tensor): void {
  assertSameShape(a.shape, b.shape, 'mul forward');
  assertSameShape(a.shape, out.shape, 'mul forward out');
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] * b.data[i];
}

export function mulBackward(a: Tensor, b: Tensor, out: Tensor): void {
  assertSameShape(a.shape, b.shape, 'mul backward');
  assertSameShape(a.shape, out.shape, 'mul backward out');
  for (let i = 0; i < out.grad.length; i++) {
    a.grad[i] += out.grad[i] * b.data[i];
    b.grad[i] += out.grad[i] * a.data[i];
  }
}

export function divForward(a: Tensor, b: Tensor, out: Tensor): void {
  assertSameShape(a.shape, b.shape, 'div forward');
  assertSameShape(a.shape, out.shape, 'div forward out');
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] / b.data[i];
}

export function divBackward(a: Tensor, b: Tensor, out: Tensor): void {
  assertSameShape(a.shape, b.shape, 'div backward');
  assertSameShape(a.shape, out.shape, 'div backward out');
  for (let i = 0; i < out.grad.length; i++) {
    const bv = b.data[i];
    a.grad[i] += out.grad[i] / bv;
    b.grad[i] += (-out.grad[i] * a.data[i]) / (bv * bv);
  }
}

export function squareForward(a: Tensor, out: Tensor): void {
  assertSameShape(a.shape, out.shape, 'square forward');
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] * a.data[i];
}

export function squareBackward(a: Tensor, out: Tensor): void {
  assertSameShape(a.shape, out.shape, 'square backward');
  for (let i = 0; i < out.grad.length; i++) a.grad[i] += out.grad[i] * 2 * a.data[i];
}

export function sqrtForward(a: Tensor, out: Tensor): void {
  assertSameShape(a.shape, out.shape, 'sqrt forward');
  for (let i = 0; i < out.data.length; i++) out.data[i] = Math.sqrt(a.data[i]);
}

export function sqrtBackward(a: Tensor, out: Tensor): void {
  assertSameShape(a.shape, out.shape, 'sqrt backward');
  for (let i = 0; i < out.grad.length; i++) {
    a.grad[i] += (out.grad[i] * 0.5) / Math.sqrt(a.data[i]);
  }
}

export function sumForward(a: Tensor, out: Tensor): void {
  assertScalar(out, 'sum forward out');
  let total = 0;
  for (let i = 0; i < a.data.length; i++) total += a.data[i];
  out.data[0] = total;
}

export function sumBackward(a: Tensor, out: Tensor): void {
  assertScalar(out, 'sum backward out');
  const g = out.grad[0];
  for (let i = 0; i < a.grad.length; i++) a.grad[i] += g;
}

export function meanForward(a: Tensor, out: Tensor): void {
  assertScalar(out, 'mean forward out');
  if (a.data.length === 0) throw new Error('mean forward: empty tensor');
  let total = 0;
  for (let i = 0; i < a.data.length; i++) total += a.data[i];
  out.data[0] = total / a.data.length;
}

export function meanBackward(a: Tensor, out: Tensor): void {
  assertScalar(out, 'mean backward out');
  if (a.data.length === 0) throw new Error('mean backward: empty tensor');
  const scale = out.grad[0] / a.data.length;
  for (let i = 0; i < a.grad.length; i++) a.grad[i] += scale;
}

export function atomicOpForward(kind: AtomicOpKind, inputs: readonly Tensor[], out: Tensor): void {
  if (isActivationKind(kind)) {
    assertArity(kind, inputs, 1);
    activationForward(kind, inputs[0], out);
    return;
  }
  switch (kind) {
    case 'add':
      assertArity(kind, inputs, 2);
      addForward(inputs[0], inputs[1], out);
      return;
    case 'sub':
      assertArity(kind, inputs, 2);
      subForward(inputs[0], inputs[1], out);
      return;
    case 'mul':
      assertArity(kind, inputs, 2);
      mulForward(inputs[0], inputs[1], out);
      return;
    case 'div':
      assertArity(kind, inputs, 2);
      divForward(inputs[0], inputs[1], out);
      return;
    case 'matmul':
      assertArity(kind, inputs, 2);
      matmulForward(inputs[0], inputs[1], out);
      return;
    case 'square':
      assertArity(kind, inputs, 1);
      squareForward(inputs[0], out);
      return;
    case 'sqrt':
      assertArity(kind, inputs, 1);
      sqrtForward(inputs[0], out);
      return;
    case 'sum':
      assertArity(kind, inputs, 1);
      sumForward(inputs[0], out);
      return;
    case 'mean':
      assertArity(kind, inputs, 1);
      meanForward(inputs[0], out);
      return;
  }
}

export function atomicOpBackward(kind: AtomicOpKind, inputs: readonly Tensor[], out: Tensor): void {
  if (isActivationKind(kind)) {
    assertArity(kind, inputs, 1);
    activationBackward(kind, inputs[0], out);
    return;
  }
  switch (kind) {
    case 'add':
      assertArity(kind, inputs, 2);
      addBackward(inputs[0], inputs[1], out);
      return;
    case 'sub':
      assertArity(kind, inputs, 2);
      subBackward(inputs[0], inputs[1], out);
      return;
    case 'mul':
      assertArity(kind, inputs, 2);
      mulBackward(inputs[0], inputs[1], out);
      return;
    case 'div':
      assertArity(kind, inputs, 2);
      divBackward(inputs[0], inputs[1], out);
      return;
    case 'matmul':
      assertArity(kind, inputs, 2);
      matmulBackward(inputs[0], inputs[1], out);
      return;
    case 'square':
      assertArity(kind, inputs, 1);
      squareBackward(inputs[0], out);
      return;
    case 'sqrt':
      assertArity(kind, inputs, 1);
      sqrtBackward(inputs[0], out);
      return;
    case 'sum':
      assertArity(kind, inputs, 1);
      sumBackward(inputs[0], out);
      return;
    case 'mean':
      assertArity(kind, inputs, 1);
      meanBackward(inputs[0], out);
      return;
  }
}

function assertArity(kind: AtomicOpKind, inputs: readonly Tensor[], expected: number): void {
  if (inputs.length !== expected) {
    throw new Error(`op '${kind}' expects ${expected} input(s), got ${inputs.length}`);
  }
}
