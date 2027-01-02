import { type OptimizerKind } from './ops';
import { type Tensor } from './tensor';

export interface OptimizerConfig {
  kind: OptimizerKind;
  lr: number;
  momentum?: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
  gradClipNorm?: number;
}

export interface OptimizableParam {
  id: string;
  tensor: Tensor;
  frozen?: boolean;
}

interface ParamState {
  m: Float32Array;
  v: Float32Array;
}

export const DEFAULT_GRAD_CLIP_NORM = 5.0;

/**
 * Scales gradients of all non-frozen parameters in place so their combined L2
 * norm does not exceed maxNorm. Leaves gradients untouched if the norm is
 * already <= maxNorm or non-finite. Returns the pre-clip L2 norm.
 */
export function clipGradientsByL2Norm(
  params: readonly OptimizableParam[],
  maxNorm = DEFAULT_GRAD_CLIP_NORM,
): number {
  let sumSq = 0;
  for (let i = 0; i < params.length; i++) {
    const param = params[i];
    if (param.frozen) continue;
    const grad = param.tensor.grad;
    for (let j = 0; j < grad.length; j++) {
      const g = grad[j];
      sumSq += g * g;
    }
  }
  const norm = Math.sqrt(sumSq);
  if (maxNorm > 0 && Number.isFinite(norm) && norm > maxNorm) {
    const scale = maxNorm / norm;
    for (let i = 0; i < params.length; i++) {
      const param = params[i];
      if (param.frozen) continue;
      const grad = param.tensor.grad;
      for (let j = 0; j < grad.length; j++) {
        grad[j] *= scale;
      }
    }
  }
  return norm;
}

export class Optimizer {
  private config: Required<OptimizerConfig>;
  private readonly states = new Map<string, ParamState>();
  private _stepCount = 0;

  constructor(config: OptimizerConfig) {
    this.config = {
      kind: config.kind,
      lr: config.lr,
      momentum: config.momentum ?? 0.9,
      beta1: config.beta1 ?? 0.9,
      beta2: config.beta2 ?? 0.999,
      eps: config.eps ?? 1e-8,
      gradClipNorm: config.gradClipNorm ?? DEFAULT_GRAD_CLIP_NORM,
    };
  }

  get stepCount(): number {
    return this._stepCount;
  }

  getConfig(): Readonly<Required<OptimizerConfig>> {
    return { ...this.config };
  }

  reset(): void {
    this.states.clear();
    this._stepCount = 0;
  }

  private getState(param: OptimizableParam): ParamState {
    const existing = this.states.get(param.id);
    const size = param.tensor.data.length;
    if (existing && existing.m.length === size) {
      return existing;
    }
    const created: ParamState = {
      m: new Float32Array(size),
      v: new Float32Array(size),
    };
    this.states.set(param.id, created);
    return created;
  }

  step(params: readonly OptimizableParam[]): number {
    this._stepCount += 1;
    const { kind, lr, momentum, beta1, beta2, eps, gradClipNorm } = this.config;
    if (kind === 'none') {
      return 0;
    }

    const preClipNorm = clipGradientsByL2Norm(params, gradClipNorm);
    const t = this._stepCount;
    const biasCorr1 = 1 - Math.pow(beta1, t);
    const biasCorr2 = 1 - Math.pow(beta2, t);

    for (let i = 0; i < params.length; i++) {
      const param = params[i];
      if (param.frozen) continue;

      const data = param.tensor.data;
      const grad = param.tensor.grad;

      if (kind === 'sgd') {
        for (let j = 0; j < data.length; j++) {
          data[j] -= lr * grad[j];
        }
      } else if (kind === 'momentum') {
        const state = this.getState(param);
        for (let j = 0; j < data.length; j++) {
          const v = momentum * state.v[j] + grad[j];
          state.v[j] = v;
          data[j] -= lr * v;
        }
      } else if (kind === 'adam') {
        const state = this.getState(param);
        for (let j = 0; j < data.length; j++) {
          const g = grad[j];
          const m = beta1 * state.m[j] + (1 - beta1) * g;
          const v = beta2 * state.v[j] + (1 - beta2) * g * g;
          state.m[j] = m;
          state.v[j] = v;
          const mHat = m / biasCorr1;
          const vHat = v / biasCorr2;
          data[j] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
        }
      }
    }

    return preClipNorm;
  }
}
