import { type DatasetSample } from '../engine/graph';
import { createSeededRng } from '../engine/tensor';

export type ToyDatasetName = 'line' | 'xor' | 'blobs' | 'spiral';

export interface LineDatasetOptions {
  count?: number;
  slope?: number;
  intercept?: number;
  noise?: number;
  seed?: number;
}

export interface XorDatasetOptions {
  samplesPerCorner?: number;
  noise?: number;
  seed?: number;
}

export interface BlobsDatasetOptions {
  count?: number;
  spread?: number;
  seed?: number;
}

export interface SpiralDatasetOptions {
  count?: number;
  turns?: number;
  noise?: number;
  seed?: number;
}

/** Deterministic standard normal draw via Box-Muller transform. */
function sampleGaussian(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-7);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Generates a 1D linear regression dataset: `y = slope * x + intercept + noise`.
 * Input key is `x`; target is scalar `y`.
 */
export function generateLineDataset(options?: LineDatasetOptions): DatasetSample[] {
  const count = options?.count ?? 20;
  const slope = options?.slope ?? 2.0;
  const intercept = options?.intercept ?? 0.5;
  const noise = options?.noise ?? 0.05;
  const rng = createSeededRng(options?.seed ?? 42);

  if (count <= 0) return [];
  const samples: DatasetSample[] = [];
  for (let i = 0; i < count; i++) {
    const x = count === 1 ? 0 : -1 + (2 * i) / (count - 1);
    const y = slope * x + intercept + sampleGaussian(rng) * noise;
    samples.push({ inputs: { x }, target: y });
  }
  return samples;
}

/**
 * Generates the classic 2D XOR classification dataset.
 * Defaults to the 4 exact canonical truth-table corners `(0,0)->0, (0,1)->1, (1,0)->1, (1,1)->0`.
 * Pass `samplesPerCorner > 1` and `noise > 0` for clustered point clouds.
 */
export function generateXorDataset(options?: XorDatasetOptions): DatasetSample[] {
  const samplesPerCorner = options?.samplesPerCorner ?? 1;
  const noise = options?.noise ?? 0;
  const rng = createSeededRng(options?.seed ?? 42);

  const corners: Array<[number, number, number]> = [
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
  ];

  const samples: DatasetSample[] = [];
  for (const [cx, cy, target] of corners) {
    for (let i = 0; i < samplesPerCorner; i++) {
      const dx = noise > 0 ? sampleGaussian(rng) * noise : 0;
      const dy = noise > 0 ? sampleGaussian(rng) * noise : 0;
      samples.push({
        inputs: { x1: cx + dx, x2: cy + dy },
        target,
      });
    }
  }
  return samples;
}

/**
 * Generates two balanced 2D Gaussian blobs centered at (-0.6, -0.6) and (0.6, 0.6).
 * Input keys are `x1`, `x2`; target is class `0` or `1`.
 */
export function generateBlobsDataset(options?: BlobsDatasetOptions): DatasetSample[] {
  const count = options?.count ?? 40;
  const spread = options?.spread ?? 0.25;
  const rng = createSeededRng(options?.seed ?? 42);

  if (count <= 0) return [];
  const class0Count = Math.ceil(count / 2);
  const class1Count = Math.floor(count / 2);
  const samples: DatasetSample[] = [];

  for (let i = 0; i < class0Count; i++) {
    samples.push({
      inputs: {
        x1: -0.6 + sampleGaussian(rng) * spread,
        x2: -0.6 + sampleGaussian(rng) * spread,
      },
      target: 0,
    });
  }
  for (let i = 0; i < class1Count; i++) {
    samples.push({
      inputs: {
        x1: 0.6 + sampleGaussian(rng) * spread,
        x2: 0.6 + sampleGaussian(rng) * spread,
      },
      target: 1,
    });
  }
  return samples;
}

/**
 * Generates two interleaved 2D Archimedes spirals normalized within ~[-1, 1].
 * Input keys are `x1`, `x2`; target is class `0` or `1`.
 */
export function generateSpiralDataset(options?: SpiralDatasetOptions): DatasetSample[] {
  const count = options?.count ?? 60;
  const turns = options?.turns ?? 1.5;
  const noise = options?.noise ?? 0.04;
  const rng = createSeededRng(options?.seed ?? 42);

  if (count <= 0) return [];
  const perClass = [Math.ceil(count / 2), Math.floor(count / 2)];
  const samples: DatasetSample[] = [];

  for (let cls = 0; cls < 2; cls++) {
    const n = perClass[cls];
    const phase = cls * Math.PI;
    for (let i = 0; i < n; i++) {
      const t = n === 1 ? 0.5 : i / (n - 1);
      const radius = 0.15 + 0.75 * t;
      const angle = phase + t * turns * 2 * Math.PI;
      samples.push({
        inputs: {
          x1: radius * Math.cos(angle) + sampleGaussian(rng) * noise,
          x2: radius * Math.sin(angle) + sampleGaussian(rng) * noise,
        },
        target: cls,
      });
    }
  }
  return samples;
}

export const TOY_DATASETS: Record<ToyDatasetName, () => DatasetSample[]> = {
  line: () => generateLineDataset(),
  xor: () => generateXorDataset(),
  blobs: () => generateBlobsDataset(),
  spiral: () => generateSpiralDataset(),
};

export function getToyDataset(name: string): DatasetSample[] {
  const generator = TOY_DATASETS[name as ToyDatasetName];
  if (!generator) {
    throw new Error(
      `Unknown toy dataset '${name}'; expected one of: ${Object.keys(TOY_DATASETS).join(', ')}`,
    );
  }
  return generator();
}
