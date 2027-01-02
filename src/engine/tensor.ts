export type Shape = readonly number[];

export interface Tensor {
  readonly shape: Shape;
  readonly data: Float32Array;
  readonly grad: Float32Array;
}

export function numel(shape: Shape): number {
  let total = 1;
  for (let i = 0; i < shape.length; i++) {
    const dim = shape[i];
    if (!Number.isInteger(dim) || dim < 0) {
      throw new Error(`Invalid tensor dimension ${dim} in shape [${shape.join(', ')}]`);
    }
    total *= dim;
  }
  return total;
}

export function shapeEquals(a: Shape, b: Shape): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function formatShape(shape: Shape): string {
  return `[${shape.join(', ')}]`;
}

export function assertSameShape(a: Shape, b: Shape, context: string): void {
  if (!shapeEquals(a, b)) {
    throw new Error(`${context}: shape mismatch ${formatShape(a)} vs ${formatShape(b)}`);
  }
}

export function createTensor(shape: Shape, values?: ArrayLike<number>): Tensor {
  const frozenShape = Object.freeze([...shape]);
  const size = numel(frozenShape);
  const data = new Float32Array(size);
  if (values !== undefined) {
    if (values.length !== size) {
      throw new Error(
        `Cannot initialize tensor of shape ${formatShape(frozenShape)} (size ${size}) with ${values.length} values`,
      );
    }
    for (let i = 0; i < size; i++) {
      data[i] = values[i];
    }
  }
  return {
    shape: frozenShape,
    data,
    grad: new Float32Array(size),
  };
}

export function scalar(value: number): Tensor {
  return createTensor([], [value]);
}

export function vector(values: ArrayLike<number>): Tensor {
  return createTensor([values.length], values);
}

export function matrix(rows: number, cols: number, values?: ArrayLike<number>): Tensor {
  return createTensor([rows, cols], values);
}

export function zeros(shape: Shape): Tensor {
  return createTensor(shape);
}

export function ones(shape: Shape): Tensor {
  const t = createTensor(shape);
  t.data.fill(1);
  return t;
}

/** Deterministic Mulberry32 PRNG producing floats in [0, 1). */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randTensor(shape: Shape, seed = 42, scale = 1): Tensor {
  const rng = createSeededRng(seed);
  const t = createTensor(shape);
  for (let i = 0; i < t.data.length; i++) {
    t.data[i] = (rng() * 2 - 1) * scale;
  }
  return t;
}

export function cloneTensor(t: Tensor): Tensor {
  return {
    shape: Object.freeze([...t.shape]),
    data: new Float32Array(t.data),
    grad: new Float32Array(t.grad),
  };
}

export function copyTensorData(dst: Tensor, values: ArrayLike<number>): void {
  if (values.length !== dst.data.length) {
    throw new Error(
      `Cannot copy ${values.length} values into tensor of shape ${formatShape(dst.shape)} (size ${dst.data.length})`,
    );
  }
  for (let i = 0; i < values.length; i++) {
    dst.data[i] = values[i];
  }
}

export function zeroGrad(t: Tensor): void {
  t.grad.fill(0);
}

export function getScalar(t: Tensor): number {
  if (t.data.length !== 1) {
    throw new Error(`Expected scalar tensor (size 1), got shape ${formatShape(t.shape)}`);
  }
  return t.data[0];
}

export function setScalar(t: Tensor, value: number): void {
  if (t.data.length !== 1) {
    throw new Error(`Expected scalar tensor (size 1), got shape ${formatShape(t.shape)}`);
  }
  t.data[0] = value;
}

export function clamp(value: number, min: number, max: number): number {
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

export function dataHasNaN(t: Tensor): boolean {
  for (let i = 0; i < t.data.length; i++) {
    if (Number.isNaN(t.data[i])) return true;
  }
  return false;
}

export function gradHasNaN(t: Tensor): boolean {
  for (let i = 0; i < t.grad.length; i++) {
    if (Number.isNaN(t.grad[i])) return true;
  }
  return false;
}

export function tensorHasNaN(t: Tensor): boolean {
  return dataHasNaN(t) || gradHasNaN(t);
}

export function formatNumber(value: number, decimals = 2): string {
  if (Number.isNaN(value)) return 'NaN';
  if (!Number.isFinite(value)) return value > 0 ? 'Infinity' : '-Infinity';
  const normalized = Math.abs(value) < 10 ** -(decimals + 4) ? 0 : value;
  const fixed = normalized.toFixed(decimals);
  return fixed === `-${(0).toFixed(decimals)}` ? (0).toFixed(decimals) : fixed;
}

export function formatTensorSummary(t: Tensor, decimals = 4, maxItems = 6): string {
  if (t.data.length === 1) {
    return formatNumber(t.data[0], decimals);
  }
  const count = Math.min(t.data.length, maxItems);
  const parts: string[] = [];
  for (let i = 0; i < count; i++) {
    parts.push(formatNumber(t.data[i], decimals));
  }
  if (t.data.length > maxItems) {
    parts.push('...');
  }
  return `[${parts.join(', ')}]`;
}
