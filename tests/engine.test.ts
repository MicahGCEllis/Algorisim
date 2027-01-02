import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  type ComputeGraph,
  type DatasetSample,
  GraphRunner,
  topologicalSort,
} from '../src/engine/graph';
import {
  type ActivationKind,
  activate,
  activateDerivative,
  activationBackward,
  activationForward,
  addBackward,
  addForward,
  bceBackward,
  bceForward,
  ceBackward,
  ceForward,
  divBackward,
  divForward,
  lossBackward,
  lossForward,
  matmulBackward,
  matmulForward,
  meanBackward,
  meanForward,
  mseBackward,
  mseForward,
  mulBackward,
  mulForward,
  neuronBackward,
  neuronForward,
  sqrtBackward,
  sqrtForward,
  squareBackward,
  squareForward,
  subBackward,
  subForward,
  sumBackward,
  sumForward,
} from '../src/engine/ops';
import {
  Optimizer,
  clipGradientsByL2Norm,
} from '../src/engine/optimizer';
import {
  type Tensor,
  formatNumber,
  formatTensorSummary,
  matrix,
  numel,
  randTensor,
  scalar,
  vector,
  zeros,
} from '../src/engine/tensor';

const FD_EPS = 1e-3;
const FD_TOL = 2e-3;
const ACTIVATIONS: readonly ActivationKind[] = ['linear', 'relu', 'sigmoid', 'tanh', 'gelu'];

function finiteDiff(fn: () => number, tensor: Tensor, index: number, eps = FD_EPS): number {
  const original = tensor.data[index];
  tensor.data[index] = original + eps;
  const plus = fn();
  tensor.data[index] = original - eps;
  const minus = fn();
  tensor.data[index] = original;
  return (plus - minus) / (2 * eps);
}

function assertGradMatchesFD(
  fn: () => number,
  tensor: Tensor,
  analyticalGrad: Float32Array,
  label: string,
): void {
  for (let i = 0; i < tensor.data.length; i++) {
    const numeric = finiteDiff(fn, tensor, i);
    const diff = Math.abs(analyticalGrad[i] - numeric);
    expect(
      diff,
      `${label}[${i}]: analytical=${analyticalGrad[i]} vs numeric=${numeric} (diff=${diff})`,
    ).toBeLessThan(FD_TOL);
  }
}

function buildCanonicalXorGraph(): ComputeGraph {
  return {
    view: '2d_classifier',
    dataset: 'xor',
    query: { inputs: ['x1', 'x2'], outputs: ['out'] },
    nodes: [
      { id: 'x1', kind: 'input', output: scalar(0) },
      { id: 'x2', kind: 'input', output: scalar(0) },
      {
        id: 'h1',
        kind: 'neuron',
        activation: 'relu',
        inputs: [
          { sourceId: 'x1', weight: scalar(0.7), weightName: 'w0' },
          { sourceId: 'x2', weight: scalar(-0.4), weightName: 'w1' },
        ],
        bias: scalar(0.2),
        output: scalar(0),
        preActivation: 0,
      },
      {
        id: 'h2',
        kind: 'neuron',
        activation: 'relu',
        inputs: [
          { sourceId: 'x1', weight: scalar(-0.5), weightName: 'w0' },
          { sourceId: 'x2', weight: scalar(0.8), weightName: 'w1' },
        ],
        bias: scalar(-0.1),
        output: scalar(0),
        preActivation: 0,
      },
      {
        id: 'out',
        kind: 'neuron',
        activation: 'sigmoid',
        inputs: [
          { sourceId: 'h1', weight: scalar(0.9), weightName: 'w0' },
          { sourceId: 'h2', weight: scalar(0.6), weightName: 'w1' },
        ],
        bias: scalar(-0.3),
        output: scalar(0),
        preActivation: 0,
      },
      {
        id: 'loss',
        kind: 'loss',
        lossKind: 'bce',
        predId: 'out',
        target: scalar(0),
        output: scalar(0),
      },
    ],
  };
}

describe('architecture boundaries', () => {
  it('src/engine has zero React or DOM imports/references', () => {
    const engineDir = join(process.cwd(), 'src', 'engine');
    const files = readdirSync(engineDir).filter((f) => f.endsWith('.ts'));
    expect(files.length).toBeGreaterThanOrEqual(4);

    for (const file of files) {
      const content = readFileSync(join(engineDir, file), 'utf8');
      expect(content, `${file} imports react`).not.toMatch(/from\s+['"]react(-dom)?['"]/);
      expect(content, `${file} references window`).not.toMatch(/\bwindow\b/);
      expect(content, `${file} references document`).not.toMatch(/\bdocument\b/);
    }
  });
});

describe('tensor helpers', () => {
  it('supports scalar, vector, matrix shapes and deterministic seeded rng', () => {
    expect(numel([])).toBe(1);
    expect(numel([2, 3])).toBe(6);

    const a = randTensor([2, 3], 42, 0.5);
    const b = randTensor([2, 3], 42, 0.5);
    const c = randTensor([2, 3], 99, 0.5);
    expect(Array.from(a.data)).toEqual(Array.from(b.data));
    expect(Array.from(a.data)).not.toEqual(Array.from(c.data));
  });

  it('formats numbers and tensor summaries cleanly', () => {
    expect(formatNumber(-0, 2)).toBe('0.00');
    expect(formatNumber(Number.NaN, 2)).toBe('NaN');
    expect(formatNumber(Number.POSITIVE_INFINITY, 2)).toBe('Infinity');
    expect(formatTensorSummary(scalar(0.9), 4)).toBe('0.9000');
    expect(formatTensorSummary(vector([0.9, 0.12]), 2)).toBe('[0.90, 0.12]');
    expect(formatTensorSummary(vector([1, 2, 3, 4]), 0, 2)).toBe('[1, 2, ...]');
  });
});

describe('finite-difference gradient checks', () => {
  it('matches finite differences for all activations', () => {
    const testInputs = [-1.7, -0.4, 0.35, 1.8];
    const upstream = vector([0.7, -1.2, 0.5, 1.4]);

    for (const act of ACTIVATIONS) {
      const x = vector(testInputs);
      const out = zeros([testInputs.length]);
      out.grad.set(upstream.data);

      activationForward(act, x, out);
      activationBackward(act, x, out);

      assertGradMatchesFD(
        () => {
          activationForward(act, x, out);
          let sum = 0;
          for (let i = 0; i < out.data.length; i++) sum += out.data[i] * upstream.data[i];
          return sum;
        },
        x,
        x.grad,
        `activation(${act})`,
      );
    }

    expect(activate('relu', 0)).toBe(0);
    expect(activateDerivative('relu', 0)).toBe(0);
    expect(activate('sigmoid', -100)).toBeCloseTo(activate('sigmoid', -40), 6);
    expect(activate('sigmoid', 100)).toBeCloseTo(activate('sigmoid', 40), 6);
  });

  it('matches finite differences for neuron inputs, weights, and bias across activations', () => {
    for (const act of ACTIVATIONS) {
      const inputs = [scalar(0.8), scalar(-0.6)];
      const weights = [scalar(0.5), scalar(-0.3)];
      const bias = scalar(0.45);
      const out = scalar(0);
      const upstreamGrad = 1.3;

      const z = neuronForward(inputs, weights, bias, act, out);
      out.grad[0] = upstreamGrad;
      neuronBackward(inputs, weights, bias, act, z, out);

      const objective = () => {
        neuronForward(inputs, weights, bias, act, out);
        return out.data[0] * upstreamGrad;
      };

      assertGradMatchesFD(objective, inputs[0], inputs[0].grad, `neuron(${act}).x0`);
      assertGradMatchesFD(objective, inputs[1], inputs[1].grad, `neuron(${act}).x1`);
      assertGradMatchesFD(objective, weights[0], weights[0].grad, `neuron(${act}).w0`);
      assertGradMatchesFD(objective, weights[1], weights[1].grad, `neuron(${act}).w1`);
      assertGradMatchesFD(objective, bias, bias.grad, `neuron(${act}).b`);
    }
  });

  it('matches finite differences for mse, bce, and ce losses', () => {
    // MSE (vector)
    {
      const pred = vector([0.2, 1.5, -0.7]);
      const target = vector([0.0, 1.0, 0.5]);
      const out = scalar(0);
      mseForward(pred, target, out);
      out.grad[0] = 1;
      mseBackward(pred, target, out);
      assertGradMatchesFD(() => mseForward(pred, target, out), pred, pred.grad, 'mse');
    }

    // BCE (scalar and vector)
    {
      const pred = scalar(0.73);
      const target = scalar(1);
      const out = scalar(0);
      bceForward(pred, target, out);
      out.grad[0] = 1;
      bceBackward(pred, target, out);
      assertGradMatchesFD(() => bceForward(pred, target, out), pred, pred.grad, 'bce.scalar');

      const predVec = vector([0.2, 0.85, 0.4]);
      const targetVec = vector([0, 1, 1]);
      bceForward(predVec, targetVec, out);
      out.grad[0] = 1;
      bceBackward(predVec, targetVec, out);
      assertGradMatchesFD(() => bceForward(predVec, targetVec, out), predVec, predVec.grad, 'bce.vec');
    }

    // CE (1D and 2D batch, including large logits for stability)
    {
      const logits1D = vector([100.2, 101.4, 99.7]);
      const target1D = vector([0, 1, 0]);
      const out = scalar(0);
      const loss1D = ceForward(logits1D, target1D, out);
      expect(Number.isFinite(loss1D)).toBe(true);
      out.grad[0] = 1;
      ceBackward(logits1D, target1D, out);
      assertGradMatchesFD(() => ceForward(logits1D, target1D, out), logits1D, logits1D.grad, 'ce.1d');

      const logits2D = matrix(2, 3, [0.5, -0.2, 1.1, -1.0, 2.0, 0.3]);
      const target2D = matrix(2, 3, [0, 0, 1, 0, 1, 0]);
      ceForward(logits2D, target2D, out);
      out.grad[0] = 1;
      ceBackward(logits2D, target2D, out);
      assertGradMatchesFD(() => ceForward(logits2D, target2D, out), logits2D, logits2D.grad, 'ce.2d');
    }
  });

  it('matches finite differences for matmul', () => {
    const a = matrix(2, 3, [0.4, -0.7, 1.2, -0.3, 0.9, 0.5]);
    const b = matrix(3, 2, [0.8, -0.5, 0.2, 1.1, -0.6, 0.3]);
    const out = zeros([2, 2]);
    const coeff = matrix(2, 2, [1.2, -0.7, 0.4, 0.9]);
    out.grad.set(coeff.data);

    matmulForward(a, b, out);
    matmulBackward(a, b, out);

    const objective = () => {
      matmulForward(a, b, out);
      let s = 0;
      for (let i = 0; i < out.data.length; i++) s += out.data[i] * coeff.data[i];
      return s;
    };

    assertGradMatchesFD(objective, a, a.grad, 'matmul.A');
    assertGradMatchesFD(objective, b, b.grad, 'matmul.B');
  });

  it('matches finite differences for all atomic ops', () => {
    const coeff = vector([0.6, -1.1, 0.8]);

    // Binary ops
    const binaryCases: Array<[string, typeof addForward, typeof addBackward]> = [
      ['add', addForward, addBackward],
      ['sub', subForward, subBackward],
      ['mul', mulForward, mulBackward],
      ['div', divForward, divBackward],
    ];
    for (const [name, fwd, bwd] of binaryCases) {
      const a = vector([0.9, -1.3, 0.5]);
      const b = vector([1.2, 0.7, -0.8]);
      const out = zeros([3]);
      out.grad.set(coeff.data);
      fwd(a, b, out);
      bwd(a, b, out);

      const obj = () => {
        fwd(a, b, out);
        let s = 0;
        for (let i = 0; i < out.data.length; i++) s += out.data[i] * coeff.data[i];
        return s;
      };
      assertGradMatchesFD(obj, a, a.grad, `${name}.a`);
      assertGradMatchesFD(obj, b, b.grad, `${name}.b`);
    }

    // Unary ops
    {
      const a = vector([0.8, -1.2, 0.5]);
      const out = zeros([3]);
      out.grad.set(coeff.data);
      squareForward(a, out);
      squareBackward(a, out);
      assertGradMatchesFD(
        () => {
          squareForward(a, out);
          let s = 0;
          for (let i = 0; i < out.data.length; i++) s += out.data[i] * coeff.data[i];
          return s;
        },
        a,
        a.grad,
        'square',
      );
    }
    {
      const a = vector([0.5, 1.4, 2.7]);
      const out = zeros([3]);
      out.grad.set(coeff.data);
      sqrtForward(a, out);
      sqrtBackward(a, out);
      assertGradMatchesFD(
        () => {
          sqrtForward(a, out);
          let s = 0;
          for (let i = 0; i < out.data.length; i++) s += out.data[i] * coeff.data[i];
          return s;
        },
        a,
        a.grad,
        'sqrt',
      );
    }

    // Reductions
    {
      const a = vector([0.4, -0.9, 1.7]);
      const out = scalar(0);
      out.grad[0] = 1.5;
      sumForward(a, out);
      sumBackward(a, out);
      assertGradMatchesFD(
        () => {
          sumForward(a, out);
          return out.data[0] * 1.5;
        },
        a,
        a.grad,
        'sum',
      );
    }
    {
      const a = vector([0.4, -0.9, 1.7]);
      const out = scalar(0);
      out.grad[0] = 1.5;
      meanForward(a, out);
      meanBackward(a, out);
      assertGradMatchesFD(
        () => {
          meanForward(a, out);
          return out.data[0] * 1.5;
        },
        a,
        a.grad,
        'mean',
      );
    }
  });

  it('accumulates (+=) gradients across repeated backward calls', () => {
    const a = vector([1, 2]);
    const b = vector([3, 4]);
    const out = zeros([2]);
    out.grad.set([1, 1]);
    addForward(a, b, out);
    addBackward(a, b, out);
    addBackward(a, b, out);
    expect(Array.from(a.grad)).toEqual([2, 2]);
    expect(Array.from(b.grad)).toEqual([2, 2]);

    const pred = scalar(0.5);
    const target = scalar(1);
    const lossOut = scalar(0);
    lossForward('bce', pred, target, lossOut);
    lossOut.grad[0] = 1;
    lossBackward('bce', pred, target, lossOut);
    const first = pred.grad[0];
    lossBackward('bce', pred, target, lossOut);
    expect(pred.grad[0]).toBeCloseTo(first * 2, 5);
  });
});

describe('optimizer and gradient clipping', () => {
  it('updates parameters cleanly for sgd, momentum, adam, and none', () => {
    // SGD
    const pSgd = scalar(1.0);
    pSgd.grad[0] = 0.5;
    const sgd = new Optimizer({ kind: 'sgd', lr: 0.1 });
    sgd.step([{ id: 'p', tensor: pSgd }]);
    expect(pSgd.data[0]).toBeCloseTo(0.95, 6);
    expect(sgd.stepCount).toBe(1);

    // Momentum
    const pMom = scalar(1.0);
    const mom = new Optimizer({ kind: 'momentum', lr: 0.1, momentum: 0.9 });
    pMom.grad[0] = 1.0;
    mom.step([{ id: 'p', tensor: pMom }]); // v = 1.0, p = 0.9
    pMom.grad[0] = 1.0;
    mom.step([{ id: 'p', tensor: pMom }]); // v = 1.9, p = 0.71
    expect(pMom.data[0]).toBeCloseTo(0.71, 6);
    expect(mom.stepCount).toBe(2);

    // Adam (step 1 with beta1=0.9, beta2=0.999)
    const pAdam = scalar(1.0);
    const adam = new Optimizer({ kind: 'adam', lr: 0.1 });
    pAdam.grad[0] = 1.0;
    adam.step([{ id: 'p', tensor: pAdam }]); // mHat=1, vHat=1 => delta ~= -0.1
    expect(pAdam.data[0]).toBeCloseTo(0.9, 5);
    expect(adam.stepCount).toBe(1);

    // None
    const pNone = scalar(1.0);
    pNone.grad[0] = 10.0;
    const none = new Optimizer({ kind: 'none', lr: 0.1 });
    none.step([{ id: 'p', tensor: pNone }]);
    expect(pNone.data[0]).toBe(1.0);
    expect(none.stepCount).toBe(1);
  });

  it('clips non-frozen gradients by combined L2 norm at 5.0', () => {
    const p1 = vector([0, 0]);
    const p2 = scalar(0);
    p1.grad.set([6, 8]); // norm 10
    p2.grad[0] = 100; // frozen, must not affect clip norm

    const preClip = clipGradientsByL2Norm(
      [
        { id: 'p1', tensor: p1 },
        { id: 'p2', tensor: p2, frozen: true },
      ],
      5.0,
    );
    expect(preClip).toBeCloseTo(10.0, 5);
    expect(p1.grad[0]).toBeCloseTo(3.0, 5);
    expect(p1.grad[1]).toBeCloseTo(4.0, 5);
    expect(p2.grad[0]).toBe(100);
  });

  it('keeps frozen: true params unchanged after optimizer step and trainEpoch', () => {
    const frozenParam = scalar(2.5);
    frozenParam.grad[0] = 1.5;
    const freeParam = scalar(2.5);
    freeParam.grad[0] = 1.5;

    const opt = new Optimizer({ kind: 'adam', lr: 0.1 });
    opt.step([
      { id: 'frozen', tensor: frozenParam, frozen: true },
      { id: 'free', tensor: freeParam, frozen: false },
    ]);
    expect(frozenParam.data[0]).toBe(2.5);
    expect(freeParam.data[0]).not.toBe(2.5);

    const graph = buildCanonicalXorGraph();
    const h1 = graph.nodes.find((n) => n.id === 'h1')!;
    if (h1.kind !== 'neuron') throw new Error('expected neuron h1');
    h1.frozen = true;
    const w0Before = h1.inputs[0].weight.data[0];
    const w1Before = h1.inputs[1].weight.data[0];
    const bBefore = h1.bias.data[0];

    const outNode = graph.nodes.find((n) => n.id === 'out')!;
    if (outNode.kind !== 'neuron') throw new Error('expected neuron out');
    const outBiasBefore = outNode.bias.data[0];

    const runner = new GraphRunner(graph, { kind: 'adam', lr: 0.05 });
    runner.trainEpoch([
      { inputs: { x1: 0, x2: 0 }, target: 0 },
      { inputs: { x1: 1, x2: 0 }, target: 1 },
    ]);

    expect(h1.inputs[0].weight.data[0]).toBe(w0Before);
    expect(h1.inputs[1].weight.data[0]).toBe(w1Before);
    expect(h1.bias.data[0]).toBe(bBefore);
    expect(outNode.bias.data[0]).not.toBe(outBiasBefore);
  });

  it('divides accumulated gradients by samples.length before L2 clipping in trainEpoch', () => {
    // y = w*x + b with w=0, b=0, x=1, target=1.5 => d(mse)/dw = d(mse)/db = 2*(0-1.5) = -3.0.
    // Over 4 identical samples:
    //   unaveraged sum = [-12, -12] (norm 16.97 > 5.0 => would clip to [-3.5355, -3.5355])
    //   averaged mean  = [-3, -3]   (norm 4.24  < 5.0 => unclipped => exact SGD step w = 0.3)
    const graph: ComputeGraph = {
      nodes: [
        { id: 'x', kind: 'input', output: scalar(0) },
        {
          id: 'y',
          kind: 'neuron',
          activation: 'linear',
          inputs: [{ sourceId: 'x', weight: scalar(0), weightName: 'w0' }],
          bias: scalar(0),
          output: scalar(0),
          preActivation: 0,
        },
        {
          id: 'loss',
          kind: 'loss',
          lossKind: 'mse',
          predId: 'y',
          target: scalar(0),
          output: scalar(0),
        },
      ],
    };

    const runner = new GraphRunner(graph, { kind: 'sgd', lr: 0.1, gradClipNorm: 5.0 });
    const samples: DatasetSample[] = [
      { inputs: { x: 1 }, target: 1.5 },
      { inputs: { x: 1 }, target: 1.5 },
      { inputs: { x: 1 }, target: 1.5 },
      { inputs: { x: 1 }, target: 1.5 },
    ];
    runner.trainEpoch(samples);

    const yNode = runner.getNode('y');
    if (yNode.kind !== 'neuron') throw new Error('expected neuron');
    expect(yNode.inputs[0].weight.data[0]).toBeCloseTo(0.3, 5);
    expect(yNode.bias.data[0]).toBeCloseTo(0.3, 5);
    expect(yNode.inputs[0].weight.grad[0]).toBeCloseTo(-3.0, 5);
    expect(yNode.bias.grad[0]).toBeCloseTo(-3.0, 5);
  });
});

describe('GraphRunner micro-step tracer and validation', () => {
  it('produces exact symbolic and substituted equations through forward and backward phases', () => {
    const graph = buildCanonicalXorGraph();
    const runner = new GraphRunner(graph, { kind: 'adam', lr: 0.05 });

    runner.resetMicroStep({ inputs: { x1: 1, x2: 0 }, target: 1 });
    expect(runner.phase).toBe('forward');

    const traces = [];
    let step = runner.stepNextNode();
    while (step !== null) {
      traces.push(step);
      step = runner.stepNextNode();
    }

    expect(runner.phase).toBe('done');
    expect(traces.map((t) => `${t.phase}:${t.nodeId}`)).toEqual([
      'forward:x1',
      'forward:x2',
      'forward:h1',
      'forward:h2',
      'forward:out',
      'forward:loss',
      'backward:loss',
      'backward:out',
      'backward:h2',
      'backward:h1',
      'backward:x2',
      'backward:x1',
    ]);

    const h1Fwd = traces.find((t) => t.phase === 'forward' && t.nodeId === 'h1')!;
    expect(h1Fwd.formulaSymbolic).toBe('relu(w0*x1 + w1*x2 + b)');
    expect(h1Fwd.formulaSubstituted).toBe('relu(0.70*1.00 + -0.40*0.00 + 0.20)');
    expect(h1Fwd.preActivation).toBeCloseTo(0.9, 5);
    expect(h1Fwd.outputSummary).toBe('0.9000');
    expect(h1Fwd.hasNaN).toBe(false);

    const h1Bwd = traces.find((t) => t.phase === 'backward' && t.nodeId === 'h1')!;
    expect(h1Bwd.gradSummary).toContain('dL/dout=');
    expect(h1Bwd.gradSummary).toContain('dL/dw0=');
    expect(h1Bwd.gradSummary).toContain('dL/dw1=');
    expect(h1Bwd.gradSummary).toContain('dL/db=');
    expect(h1Bwd.hasNaN).toBe(false);
    expect(runner.getTraceHistory().length).toBe(12);
  });

  it('flags NaN propagation in StepTrace.hasNaN', () => {
    const graph = buildCanonicalXorGraph();
    const runner = new GraphRunner(graph);
    runner.resetMicroStep({ inputs: { x1: Number.NaN, x2: 0 }, target: 1 });

    const x1Trace = runner.stepNextNode()!;
    runner.stepNextNode(); // x2
    const h1Trace = runner.stepNextNode()!;

    expect(x1Trace.hasNaN).toBe(true);
    expect(h1Trace.hasNaN).toBe(true);
  });

  it('rejects cycles, duplicate ids, unknown references, and shape mismatches', () => {
    expect(() =>
      topologicalSort({
        nodes: [
          { id: 'a', kind: 'op', op: 'relu', inputIds: ['b'], output: scalar(0) },
          { id: 'b', kind: 'op', op: 'relu', inputIds: ['a'], output: scalar(0) },
        ],
      }),
    ).toThrow(/Cycle/);

    expect(() =>
      topologicalSort({
        nodes: [
          { id: 'x', kind: 'input', output: scalar(0) },
          { id: 'x', kind: 'input', output: scalar(0) },
        ],
      }),
    ).toThrow(/Duplicate/);

    expect(() =>
      topologicalSort({
        nodes: [{ id: 'a', kind: 'op', op: 'relu', inputIds: ['missing'], output: scalar(0) }],
      }),
    ).toThrow(/unknown node/);

    expect(() => addForward(vector([1, 2]), vector([1, 2, 3]), vector([0, 0]))).toThrow(
      /shape mismatch/,
    );
    expect(() => matmulForward(matrix(2, 3), matrix(4, 2), matrix(2, 2))).toThrow(
      /inner dimensions/,
    );
    expect(() => mseForward(vector([1, 2]), vector([1]), scalar(0))).toThrow(/shape mismatch/);

    const runner = new GraphRunner(buildCanonicalXorGraph());
    expect(() => runner.trainEpoch([])).toThrow(/at least one sample/);
  });
});

describe('XOR 2-2-1 convergence exit gate', () => {
  it('converges to < 0.05 BCE loss in <= 400 Adam steps using deterministic canonical weights', () => {
    const graph = buildCanonicalXorGraph();
    const runner = new GraphRunner(graph, { kind: 'adam', lr: 0.05 });
    const xorSamples: DatasetSample[] = [
      { inputs: { x1: 0, x2: 0 }, target: 0 },
      { inputs: { x1: 0, x2: 1 }, target: 1 },
      { inputs: { x1: 1, x2: 0 }, target: 1 },
      { inputs: { x1: 1, x2: 1 }, target: 0 },
    ];

    let metrics = { avgLoss: Number.POSITIVE_INFINITY, accuracy: 0 };
    while (runner.stepCount < 400 && metrics.avgLoss >= 0.05) {
      metrics = runner.trainEpoch(xorSamples);
    }

    expect(runner.stepCount).toBeLessThanOrEqual(400);
    expect(metrics.avgLoss).toBeLessThan(0.05);
    expect(metrics.accuracy).toBe(1);

    for (const sample of xorSamples) {
      const pred = runner.predict(sample.inputs)[0];
      expect(pred >= 0.5 ? 1 : 0).toBe(sample.target);
    }
  });
});
