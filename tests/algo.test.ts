import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_LAYOUT_OPTIONS,
  applyLayout,
  computeLayout,
  nodesOverlap,
} from '../src/algo/layout';
import { ALGO_VIEW_TYPES, type AlgoDocument, parseAlgo } from '../src/algo/parser';
import { formatAlgoFloat, serializeAlgo } from '../src/algo/serializer';
import {
  generateBlobsDataset,
  generateLineDataset,
  generateSpiralDataset,
  generateXorDataset,
  getToyDataset,
} from '../src/datasets/toyDatasets';
import {
  type ComputeGraph,
  GraphRunner,
  type NeuronNode,
  type NodePosition,
} from '../src/engine/graph';
import { scalar } from '../src/engine/tensor';

function assertPureModuleDir(dirParts: string[]): void {
  const dir = join(process.cwd(), ...dirParts);
  const files = readdirSync(dir).filter((f) => f.endsWith('.ts'));
  expect(files.length).toBeGreaterThan(0);

  for (const file of files) {
    const content = readFileSync(join(dir, file), 'utf8');
    expect(content, `${file} imports react`).not.toMatch(/from\s+['"]react(-dom)?['"]/);
    expect(content, `${file} imports tauri`).not.toMatch(/from\s+['"]@tauri-apps\//);
    expect(content, `${file} references window`).not.toMatch(/\bwindow\b/);
    expect(content, `${file} references document`).not.toMatch(/\bdocument\b/);
  }
}

function assertNoOverlaps(
  positions: Record<string, NodePosition>,
  nodeWidth = DEFAULT_LAYOUT_OPTIONS.nodeWidth,
  nodeHeight = DEFAULT_LAYOUT_OPTIONS.nodeHeight,
): void {
  const ids = Object.keys(positions);
  for (let i = 0; i < ids.length; i++) {
    for (let j = i + 1; j < ids.length; j++) {
      const a = ids[i];
      const b = ids[j];
      expect(
        nodesOverlap(positions[a], positions[b], nodeWidth, nodeHeight),
        `Nodes '${a}' (${JSON.stringify(positions[a])}) and '${b}' (${JSON.stringify(positions[b])}) overlap`,
      ).toBe(false);
    }
  }
}

function assertSameGraphStructureAndWeights(
  a: AlgoDocument,
  b: AlgoDocument,
  weightTol = 1e-3,
): void {
  expect(b.view).toBe(a.view);
  expect(b.dataset).toBe(a.dataset);
  expect(b.optimizer.kind).toBe(a.optimizer.kind);
  expect(Math.abs(b.optimizer.lr - a.optimizer.lr)).toBeLessThan(weightTol);
  expect(b.query).toEqual(a.query);
  expect(b.graph.nodes.map((n) => [n.id, n.kind])).toEqual(
    a.graph.nodes.map((n) => [n.id, n.kind]),
  );

  for (let i = 0; i < a.graph.nodes.length; i++) {
    const na = a.graph.nodes[i];
    const nb = b.graph.nodes[i];
    expect(nb.pos).toEqual(na.pos);
    if (na.kind === 'neuron' && nb.kind === 'neuron') {
      expect(nb.activation).toBe(na.activation);
      expect(nb.frozen).toBe(na.frozen);
      expect(nb.inputs.map((x) => x.sourceId)).toEqual(na.inputs.map((x) => x.sourceId));
      for (let w = 0; w < na.inputs.length; w++) {
        expect(Math.abs(nb.inputs[w].weight.data[0] - na.inputs[w].weight.data[0])).toBeLessThan(
          weightTol,
        );
      }
      expect(Math.abs(nb.bias.data[0] - na.bias.data[0])).toBeLessThan(weightTol);
    } else if ((na.kind === 'param' && nb.kind === 'param') || (na.kind === 'const' && nb.kind === 'const')) {
      expect(nb.output.shape).toEqual(na.output.shape);
      for (let k = 0; k < na.output.data.length; k++) {
        expect(Math.abs(nb.output.data[k] - na.output.data[k])).toBeLessThan(weightTol);
      }
    } else if (na.kind === 'op' && nb.kind === 'op') {
      expect(nb.op).toBe(na.op);
      expect(nb.inputIds).toEqual(na.inputIds);
      expect(nb.output.shape).toEqual(na.output.shape);
    } else if (na.kind === 'loss' && nb.kind === 'loss') {
      expect(nb.lossKind).toBe(na.lossKind);
      expect(nb.predId).toBe(na.predId);
      expect(nb.targetId).toBe(na.targetId);
    }
  }
}

describe('architecture boundaries', () => {
  it('src/algo and src/datasets have zero React, DOM, or Tauri imports/references', () => {
    assertPureModuleDir(['src', 'algo']);
    assertPureModuleDir(['src', 'datasets']);
  });
});

describe('parseAlgo valid syntax', () => {
  it('supports all view types and optimizer kinds', () => {
    const opts = ['sgd', 'momentum', 'adam', 'none'] as const;
    for (let i = 0; i < ALGO_VIEW_TYPES.length; i++) {
      const view = ALGO_VIEW_TYPES[i];
      const opt = opts[i % opts.length];
      const lr = opt === 'none' ? '0.00' : '0.01';
      const res = parseAlgo(`view ${view}\nin x\nopt ${opt}(lr=${lr})\n`);
      expect(res.ok).toBe(true);
      if (res.ok) {
        expect(res.doc.view).toBe(view);
        expect(res.doc.optimizer).toEqual({ kind: opt, lr: Number(lr) });
      }
    }
  });

  it('parses frozen neurons, manual @(x,y) positions, and deterministic rand weights', () => {
    const src = [
      '# header comment',
      'view scalar_trace',
      '',
      'in x @(80, 60)',
      'node h = tanh | x[rand] | bias rand frozen @(300,60)',
      'loss mse(h, target) @(520, 60)',
      'opt sgd(lr=0.1)',
    ].join('\n');

    const res1 = parseAlgo(src, { seed: 123 });
    const res2 = parseAlgo(src, { seed: 123 });
    const res3 = parseAlgo(src, { seed: 999 });

    expect(res1.ok).toBe(true);
    expect(res2.ok).toBe(true);
    expect(res3.ok).toBe(true);
    if (!res1.ok || !res2.ok || !res3.ok) return;

    const h1 = res1.doc.graph.nodes[1] as NeuronNode;
    const h2 = res2.doc.graph.nodes[1] as NeuronNode;
    const h3 = res3.doc.graph.nodes[1] as NeuronNode;

    expect(res1.doc.graph.nodes[0].pos).toEqual({ x: 80, y: 60 });
    expect(h1.pos).toEqual({ x: 300, y: 60 });
    expect(res1.doc.graph.nodes[2].pos).toEqual({ x: 520, y: 60 });
    expect(h1.frozen).toBe(true);
    expect(h1.inputs[0].weight.data[0]).toBe(h2.inputs[0].weight.data[0]);
    expect(h1.bias.data[0]).toBe(h2.bias.data[0]);
    expect(h1.inputs[0].weight.data[0]).not.toBe(h3.inputs[0].weight.data[0]);

    // Serializing materializes rand values into valid float literals.
    const serialized = serializeAlgo(res1.doc);
    expect(serialized).not.toContain('rand');
    expect(serialized).toContain('frozen');
    expect(serialized).toContain('@(80,60)');
    expect(serialized).toContain('@(300,60)');
    expect(serialized).toContain('@(520,60)');
    const reparsed = parseAlgo(serialized);
    expect(reparsed.ok).toBe(true);
  });

  it('parses shaped inputs, const, param (literal & rand), atomic ops, and target node loss', () => {
    const src = [
      'view scalar_trace',
      'in x [1, 2]',
      'in y [1, 2]',
      'param w [2, 2] = [1, 0, 0, 1]',
      'param b [1, 2] = rand(seed=7)',
      'const scale = 0.5',
      'op shifted = add(xw, b)',
      'op xw = matmul(x, w)',
      'op act = relu(shifted)',
      'loss mse(act, y)',
      'opt adam(lr=0.02)',
      'query x -> act',
    ].join('\n');

    const res = parseAlgo(src);
    expect(res.ok).toBe(true);
    if (!res.ok) return;

    const nodes = new Map(res.doc.graph.nodes.map((n) => [n.id, n]));
    expect(nodes.get('xw')?.output.shape).toEqual([1, 2]);
    expect(nodes.get('shifted')?.output.shape).toEqual([1, 2]);
    expect(nodes.get('act')?.output.shape).toEqual([1, 2]);
    const lossNode = nodes.get('loss');
    expect(lossNode?.kind).toBe('loss');
    if (lossNode?.kind === 'loss') {
      expect(lossNode.targetId).toBe('y');
    }

    const runner = new GraphRunner(res.doc.graph, res.doc.optimizer);
    const out = runner.predict({ x: [2, -3] });
    expect(out.length).toBe(2);

    const serialized = serializeAlgo(res.doc);
    expect(serialized).not.toContain('rand(seed=7)');
    const reparsed = parseAlgo(serialized);
    expect(reparsed.ok).toBe(true);
    if (reparsed.ok) {
      assertSameGraphStructureAndWeights(res.doc, reparsed.doc);
    }
  });
});

describe('parseAlgo structured error reporting', () => {
  const cases: Array<{ name: string; source: string; line: number; col?: number; pattern: RegExp }> = [
    {
      name: 'missing view directive',
      source: 'in x\nnode y = linear | x[1.0] | bias 0.0\n',
      line: 1,
      col: 1,
      pattern: /Missing required 'view/,
    },
    {
      name: 'unknown view type',
      source: 'view hologram_3d\nin x\n',
      line: 1,
      col: 6,
      pattern: /Unknown view type 'hologram_3d'/,
    },
    {
      name: 'duplicate view directive',
      source: 'view regression_1d\nview 2d_classifier\n',
      line: 2,
      col: 1,
      pattern: /Duplicate 'view'/,
    },
    {
      name: 'duplicate node id',
      source: 'view regression_1d\nin x\nnode x = linear | x[1.0] | bias 0.0\n',
      line: 3,
      col: 6,
      pattern: /Duplicate identifier 'x'/,
    },
    {
      name: 'single @(x,y) on multi-input in line',
      source: 'view 2d_classifier\nin x1, x2 @(10, 20)\n',
      line: 2,
      pattern: /multiple inputs/,
    },
    {
      name: 'unknown activation',
      source: 'view regression_1d\nin x\nnode y = swish | x[1.0] | bias 0.0\n',
      line: 3,
      col: 10,
      pattern: /Unknown activation 'swish'/,
    },
    {
      name: 'missing pipe separator',
      source: 'view regression_1d\nin x\nnode y = linear x[1.0] | bias 0.0\n',
      line: 3,
      pattern: /exactly 2 '\|' separators/,
    },
    {
      name: 'NaN weight rejected',
      source: 'view regression_1d\nin x\nnode y = linear | x[NaN] | bias 0.0\n',
      line: 3,
      col: 21,
      pattern: /Invalid weight 'NaN'/,
    },
    {
      name: 'Infinity bias rejected',
      source: 'view regression_1d\nin x\nnode y = linear | x[1.0] | bias Infinity\n',
      line: 3,
      col: 33,
      pattern: /Invalid bias 'Infinity'/,
    },
    {
      name: 'malformed position suffix',
      source: 'view regression_1d\nin x @(10, bad)\n',
      line: 2,
      pattern: /Invalid position coordinates/,
    },
    {
      name: 'unknown node reference',
      source: 'view regression_1d\nin x\nnode y = linear | ghost[1.0] | bias 0.0\n',
      line: 3,
      col: 19,
      pattern: /unknown node 'ghost'/,
    },
    {
      name: 'cycle in neurons',
      source:
        'view regression_1d\nin x\nnode a = relu | x[1.0] b[1.0] | bias 0.0\nnode b = relu | a[1.0] | bias 0.0\n',
      line: 3,
      pattern: /Cycle detected/,
    },
    {
      name: 'planned M7/M8 op reports planned status',
      source: 'view text_agent\nin x [2]\nop p = softmax(x)\n',
      line: 3,
      col: 8,
      pattern: /planned for M7\/M8/,
    },
    {
      name: 'memory node reports planned status',
      source: 'view cluster_2d\nmemory m [4, 2]\n',
      line: 2,
      col: 1,
      pattern: /planned for M7/,
    },
    {
      name: 'param shape mismatch',
      source: 'view scalar_trace\nparam w [2, 2] = [1, 2, 3]\n',
      line: 2,
      pattern: /expects 4 value\(s\), got 3/,
    },
    {
      name: 'op matmul dimension mismatch',
      source: 'view scalar_trace\nin x [2, 3]\nparam w [4, 2] = [1,2,3,4,5,6,7,8]\nop y = matmul(x, w)\n',
      line: 4,
      pattern: /inner dimensions must match/,
    },
    {
      name: 'negative learning rate',
      source: 'view regression_1d\nin x\nopt adam(lr=-0.05)\n',
      line: 3,
      pattern: /Invalid learning rate/,
    },
    {
      name: 'query referencing neuron as input',
      source: 'view regression_1d\nin x\nnode y = linear | x[1.0] | bias 0.0\nquery y -> y\n',
      line: 4,
      pattern: /must be an 'in' node/,
    },
    {
      name: 'unknown directive',
      source: 'view regression_1d\nfoobar baz\n',
      line: 2,
      col: 1,
      pattern: /Unknown directive 'foobar'/,
    },
  ];

  for (const tc of cases) {
    it(`reports line/column error for: ${tc.name}`, () => {
      const res = parseAlgo(tc.source);
      expect(res.ok).toBe(false);
      if (res.ok) return;
      expect(res.errors.length).toBeGreaterThan(0);
      const err = res.errors[0];
      expect(err.line).toBe(tc.line);
      if (tc.col !== undefined) {
        expect(err.column).toBe(tc.col);
      }
      expect(err.message).toMatch(tc.pattern);
    });
  }
});

describe('serializer guarantees', () => {
  it('formats floats cleanly and rejects NaN / Infinity', () => {
    expect(formatAlgoFloat(0.7)).toBe('0.70');
    expect(formatAlgoFloat(-0.4)).toBe('-0.40');
    expect(formatAlgoFloat(0.12345)).toBe('0.1235');
    expect(formatAlgoFloat(0.123)).toBe('0.123');
    expect(formatAlgoFloat(-0.00001)).toBe('0.00');
    expect(formatAlgoFloat(-0)).toBe('0.00');
    expect(() => formatAlgoFloat(Number.NaN)).toThrow(/non-finite/);
    expect(() => formatAlgoFloat(Number.POSITIVE_INFINITY)).toThrow(/non-finite/);
    expect(() => formatAlgoFloat(Number.NEGATIVE_INFINITY)).toThrow(/non-finite/);
  });

  it('rejects serializing documents or graphs with NaN weights or missing view', () => {
    const parsed = parseAlgo(readFileSync(join(process.cwd(), 'presets', '01_linear_regression.algo'), 'utf8'));
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    const yHat = parsed.doc.graph.nodes.find((n) => n.id === 'y_hat') as NeuronNode;
    yHat.inputs[0].weight.data[0] = Number.NaN;
    expect(() => serializeAlgo(parsed.doc)).toThrow(/non-finite/);

    const bareMissingView: ComputeGraph = {
      nodes: [{ id: 'x', kind: 'input', output: scalar(0) }],
    };
    expect(() => serializeAlgo(bareMissingView)).toThrow(/view/);
  });

  it('serializes bare ComputeGraph and splits multi-input lines when includePositions is true', () => {
    const parsed = parseAlgo(readFileSync(join(process.cwd(), 'presets', '02_xor_mlp.algo'), 'utf8'));
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    applyLayout(parsed.doc.graph);
    const withPos = serializeAlgo(parsed.doc, { includePositions: true });
    expect(withPos).toContain('in x1 @(80,60)');
    expect(withPos).toContain('in x2 @(80,160)');

    const reparsed = parseAlgo(withPos);
    expect(reparsed.ok).toBe(true);
    if (reparsed.ok) {
      expect(reparsed.doc.graph.nodes[0].pos).toEqual({ x: 80, y: 60 });
      expect(reparsed.doc.graph.nodes[1].pos).toEqual({ x: 80, y: 160 });
    }

    const bareOut = serializeAlgo(parsed.doc.graph, {
      optimizer: parsed.doc.optimizer,
    });
    const bareReparsed = parseAlgo(bareOut);
    expect(bareReparsed.ok).toBe(true);
  });
});

describe('preset parse -> train -> serialize -> re-parse round-trips', () => {
  it('round-trips presets/01_linear_regression.algo through training on line dataset', () => {
    const raw = readFileSync(join(process.cwd(), 'presets', '01_linear_regression.algo'), 'utf8');
    const parsed = parseAlgo(raw);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    const untrainedSerialized = serializeAlgo(parsed.doc);
    expect(untrainedSerialized).toBe(raw);

    const dataset = getToyDataset(parsed.doc.dataset!);
    const runner = new GraphRunner(parsed.doc.graph, parsed.doc.optimizer);
    const initialWeight = (runner.getNode('y_hat') as NeuronNode).inputs[0].weight.data[0];

    let metrics = { avgLoss: Number.POSITIVE_INFINITY, accuracy: 0 };
    for (let epoch = 0; epoch < 200; epoch++) {
      metrics = runner.trainEpoch(dataset);
    }

    const learnedNode = runner.getNode('y_hat') as NeuronNode;
    expect(metrics.avgLoss).toBeLessThan(0.01);
    expect(Math.abs(learnedNode.inputs[0].weight.data[0] - 2.0)).toBeLessThan(0.1);
    expect(Math.abs(learnedNode.bias.data[0] - 0.5)).toBeLessThan(0.1);
    expect(learnedNode.inputs[0].weight.data[0]).not.toBeCloseTo(initialWeight, 2);

    const trainedSerialized = serializeAlgo(parsed.doc);
    expect(trainedSerialized.startsWith('# Linear Regression')).toBe(true);
    expect(trainedSerialized).toContain('view regression_1d');
    expect(trainedSerialized).toContain('dataset line');
    expect(trainedSerialized).toContain('loss mse(y_hat, target)');
    expect(trainedSerialized).toContain('opt adam(lr=0.05)');
    expect(trainedSerialized).toContain('query x -> y_hat');
    expect(trainedSerialized).not.toBe(raw);

    const reparsed = parseAlgo(trainedSerialized);
    expect(reparsed.ok).toBe(true);
    if (!reparsed.ok) return;

    assertSameGraphStructureAndWeights(parsed.doc, reparsed.doc);

    const reparsedRunner = new GraphRunner(reparsed.doc.graph, reparsed.doc.optimizer);
    for (const sample of dataset.slice(0, 5)) {
      const p1 = runner.predict(sample.inputs)[0];
      const p2 = reparsedRunner.predict(sample.inputs)[0];
      expect(Math.abs(p1 - p2)).toBeLessThan(1e-3);
    }

    // Second serialize is byte-for-byte identical.
    expect(serializeAlgo(reparsed.doc)).toBe(trainedSerialized);
  });

  it('round-trips presets/02_xor_mlp.algo through training on xor dataset', () => {
    const raw = readFileSync(join(process.cwd(), 'presets', '02_xor_mlp.algo'), 'utf8');
    const parsed = parseAlgo(raw);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    const untrainedSerialized = serializeAlgo(parsed.doc);
    expect(untrainedSerialized).toBe(raw);

    const dataset = getToyDataset(parsed.doc.dataset!);
    const runner = new GraphRunner(parsed.doc.graph, parsed.doc.optimizer);

    let metrics = { avgLoss: Number.POSITIVE_INFINITY, accuracy: 0 };
    while (runner.stepCount < 400 && metrics.avgLoss >= 0.05) {
      metrics = runner.trainEpoch(dataset);
    }

    expect(runner.stepCount).toBeLessThanOrEqual(400);
    expect(metrics.avgLoss).toBeLessThan(0.05);
    expect(metrics.accuracy).toBe(1);

    const trainedSerialized = serializeAlgo(parsed.doc);
    expect(trainedSerialized.startsWith('# XOR Neural Network')).toBe(true);
    expect(trainedSerialized).toContain('view 2d_classifier');
    expect(trainedSerialized).toContain('dataset xor');
    expect(trainedSerialized).toContain('in x1, x2');
    expect(trainedSerialized).toContain('loss bce(out, target)');
    expect(trainedSerialized).toContain('opt adam(lr=0.05)');
    expect(trainedSerialized).toContain('query x1, x2 -> out');
    expect(trainedSerialized).not.toBe(raw);

    const reparsed = parseAlgo(trainedSerialized);
    expect(reparsed.ok).toBe(true);
    if (!reparsed.ok) return;

    assertSameGraphStructureAndWeights(parsed.doc, reparsed.doc);

    const reparsedRunner = new GraphRunner(reparsed.doc.graph, reparsed.doc.optimizer);
    for (const sample of dataset) {
      const p1 = runner.predict(sample.inputs)[0];
      const p2 = reparsedRunner.predict(sample.inputs)[0];
      expect(Math.abs(p1 - p2)).toBeLessThan(1e-3);
      expect(p2 >= 0.5 ? 1 : 0).toBe(sample.target);
    }

    expect(serializeAlgo(reparsed.doc)).toBe(trainedSerialized);
  });
});

describe('deterministic topological auto-layout', () => {
  it('places preset graphs into deterministic non-overlapping left-to-right columns', () => {
    for (const file of ['01_linear_regression.algo', '02_xor_mlp.algo']) {
      const raw = readFileSync(join(process.cwd(), 'presets', file), 'utf8');
      const parsed = parseAlgo(raw);
      expect(parsed.ok).toBe(true);
      if (!parsed.ok) return;

      const posA = computeLayout(parsed.doc.graph);
      const posB = computeLayout(parsed.doc.graph);
      expect(posA).toEqual(posB);
      assertNoOverlaps(posA);

      for (const node of parsed.doc.graph.nodes) {
        if (node.kind === 'neuron') {
          for (const inp of node.inputs) {
            expect(posA[inp.sourceId].x).toBeLessThan(posA[node.id].x);
          }
        } else if (node.kind === 'loss') {
          expect(posA[node.predId].x).toBeLessThan(posA[node.id].x);
        }
      }
    }

    const xorRaw = readFileSync(join(process.cwd(), 'presets', '02_xor_mlp.algo'), 'utf8');
    const xorDoc = parseAlgo(xorRaw);
    expect(xorDoc.ok).toBe(true);
    if (!xorDoc.ok) return;
    const p = computeLayout(xorDoc.doc.graph);
    expect(p.x1.x).toBe(p.x2.x);
    expect(p.h1.x).toBe(p.h2.x);
    expect(p.h1.x).toBeGreaterThan(p.x1.x);
    expect(p.out.x).toBeGreaterThan(p.h1.x);
    expect(p.loss.x).toBeGreaterThan(p.out.x);
    expect(p.out.y).toBe((p.h1.y + p.h2.y) / 2);
  });

  it('respects manual positions and nudges colliding auto-placed nodes out of the way', () => {
    const src = [
      'view 2d_classifier',
      'in x1 @(80, 60)',
      'in x2',
      'node h1 = relu | x1[0.5] x2[0.5] | bias 0.0 @(300, 60)',
      'node h2 = relu | x1[0.2] x2[0.2] | bias 0.0',
      'node out = sigmoid | h1[1.0] h2[1.0] | bias 0.0',
    ].join('\n');

    const parsed = parseAlgo(src);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;

    const pos = computeLayout(parsed.doc.graph);
    expect(pos.x1).toEqual({ x: 80, y: 60 });
    expect(pos.h1).toEqual({ x: 300, y: 60 });
    assertNoOverlaps(pos);

    applyLayout(parsed.doc.graph);
    const x1Node = parsed.doc.graph.nodes.find((n) => n.id === 'x1')!;
    const h2Node = parsed.doc.graph.nodes.find((n) => n.id === 'h2')!;
    expect(x1Node.pos).toEqual({ x: 80, y: 60 });
    expect(h2Node.pos).toEqual(pos.h2);

    expect(computeLayout({ nodes: [] })).toEqual({});
  });
});

describe('toyDatasets', () => {
  it('generates deterministic line, xor, blobs, and spiral datasets with finite values', () => {
    const lineA = generateLineDataset();
    const lineB = generateLineDataset();
    const lineC = generateLineDataset({ seed: 99 });
    expect(lineA).toEqual(lineB);
    expect(lineA).not.toEqual(lineC);
    expect(lineA.length).toBe(20);
    for (const s of lineA) {
      expect(Number.isFinite(s.inputs.x as number)).toBe(true);
      expect(Number.isFinite(s.target as number)).toBe(true);
    }

    const xor = generateXorDataset();
    expect(xor).toEqual([
      { inputs: { x1: 0, x2: 0 }, target: 0 },
      { inputs: { x1: 0, x2: 1 }, target: 1 },
      { inputs: { x1: 1, x2: 0 }, target: 1 },
      { inputs: { x1: 1, x2: 1 }, target: 0 },
    ]);
    const xorCloud = generateXorDataset({ samplesPerCorner: 5, noise: 0.08, seed: 7 });
    expect(xorCloud.length).toBe(20);

    const blobsA = generateBlobsDataset();
    const blobsB = generateBlobsDataset();
    expect(blobsA).toEqual(blobsB);
    expect(blobsA.length).toBe(40);
    expect(blobsA.filter((s) => s.target === 0).length).toBe(20);
    expect(blobsA.filter((s) => s.target === 1).length).toBe(20);

    const spiralA = generateSpiralDataset();
    const spiralB = generateSpiralDataset();
    expect(spiralA).toEqual(spiralB);
    expect(spiralA.length).toBe(60);
    expect(spiralA.filter((s) => s.target === 0).length).toBe(30);
    expect(spiralA.filter((s) => s.target === 1).length).toBe(30);
    for (const s of spiralA) {
      expect(Math.abs(s.inputs.x1 as number)).toBeLessThan(1.5);
      expect(Math.abs(s.inputs.x2 as number)).toBeLessThan(1.5);
    }

    expect(() => getToyDataset('unknown_ds')).toThrow(/Unknown toy dataset/);
  });
});
