import {
  type ActivationKind,
  type AtomicOpKind,
  type LossKind,
  activateDerivative,
  atomicOpBackward,
  atomicOpForward,
  lossBackward,
  lossForward,
  neuronBackward,
  neuronForward,
} from './ops';
import { type OptimizableParam, Optimizer, type OptimizerConfig } from './optimizer';
import {
  type Tensor,
  copyTensorData,
  dataHasNaN,
  formatNumber,
  formatTensorSummary,
  gradHasNaN,
  zeroGrad,
} from './tensor';

export interface StepTrace {
  nodeId: string;
  phase: 'forward' | 'backward';
  formulaSymbolic: string;
  formulaSubstituted: string;
  preActivation?: number;
  outputSummary: string;
  gradSummary?: string;
  hasNaN: boolean;
}

export interface NodePosition {
  x: number;
  y: number;
}

export interface NeuronInput {
  sourceId: string;
  weight: Tensor;
  weightName?: string;
}

export interface InputNode {
  id: string;
  kind: 'input';
  output: Tensor;
  pos?: NodePosition;
}

export interface ConstNode {
  id: string;
  kind: 'const';
  output: Tensor;
  pos?: NodePosition;
}

export interface ParamNode {
  id: string;
  kind: 'param';
  output: Tensor;
  frozen?: boolean;
  pos?: NodePosition;
}

export interface NeuronNode {
  id: string;
  kind: 'neuron';
  activation: ActivationKind;
  inputs: NeuronInput[];
  bias: Tensor;
  frozen?: boolean;
  output: Tensor;
  preActivation: number;
  pos?: NodePosition;
}

export interface OpNode {
  id: string;
  kind: 'op';
  op: AtomicOpKind;
  inputIds: string[];
  output: Tensor;
  pos?: NodePosition;
}

export interface LossNode {
  id: string;
  kind: 'loss';
  lossKind: LossKind;
  predId: string;
  targetId?: string;
  target: Tensor;
  output: Tensor;
  pos?: NodePosition;
}

export type GraphNode = InputNode | ConstNode | ParamNode | NeuronNode | OpNode | LossNode;

export interface ComputeGraph {
  view?: string;
  dataset?: string;
  query?: { inputs: string[]; outputs: string[] };
  nodes: GraphNode[];
}

export interface DatasetSample {
  inputs: Record<string, number | ArrayLike<number>>;
  target?: number | ArrayLike<number>;
}

export interface EpochMetrics {
  avgLoss: number;
  accuracy: number;
}

export type ExecutionPhase = 'forward' | 'backward' | 'done';

function getNodeDependencies(node: GraphNode): string[] {
  switch (node.kind) {
    case 'input':
    case 'const':
    case 'param':
      return [];
    case 'neuron':
      return node.inputs.map((inp) => inp.sourceId);
    case 'op':
      return [...node.inputIds];
    case 'loss':
      return node.targetId ? [node.predId, node.targetId] : [node.predId];
  }
}

/**
 * Deterministic Kahn topological sort preserving declaration order among ready nodes.
 * Throws on duplicate IDs, missing node references, or cycles.
 */
export function topologicalSort(graph: ComputeGraph): GraphNode[] {
  const nodeMap = new Map<string, GraphNode>();
  const orderIndex = new Map<string, number>();

  for (let i = 0; i < graph.nodes.length; i++) {
    const node = graph.nodes[i];
    if (nodeMap.has(node.id)) {
      throw new Error(`Duplicate node id '${node.id}' in graph`);
    }
    nodeMap.set(node.id, node);
    orderIndex.set(node.id, i);
  }

  const inDegree = new Map<string, number>();
  const dependents = new Map<string, string[]>();
  for (const node of graph.nodes) {
    inDegree.set(node.id, 0);
    dependents.set(node.id, []);
  }

  for (const node of graph.nodes) {
    const deps = new Set(getNodeDependencies(node));
    for (const depId of deps) {
      if (!nodeMap.has(depId)) {
        throw new Error(`Node '${node.id}' references unknown node '${depId}'`);
      }
      dependents.get(depId)!.push(node.id);
      inDegree.set(node.id, inDegree.get(node.id)! + 1);
    }
  }

  const ready: string[] = [];
  for (const node of graph.nodes) {
    if (inDegree.get(node.id) === 0) {
      ready.push(node.id);
    }
  }

  const sorted: GraphNode[] = [];
  while (ready.length > 0) {
    ready.sort((a, b) => orderIndex.get(a)! - orderIndex.get(b)!);
    const currentId = ready.shift()!;
    sorted.push(nodeMap.get(currentId)!);
    for (const nextId of dependents.get(currentId)!) {
      const nextDeg = inDegree.get(nextId)! - 1;
      inDegree.set(nextId, nextDeg);
      if (nextDeg === 0) {
        ready.push(nextId);
      }
    }
  }

  if (sorted.length !== graph.nodes.length) {
    throw new Error('Cycle detected in compute graph');
  }
  return sorted;
}

function assignTensorValue(tensor: Tensor, value: number | ArrayLike<number>, label: string): void {
  if (typeof value === 'number') {
    if (tensor.data.length !== 1) {
      throw new Error(`Cannot assign scalar ${value} to tensor '${label}' of shape [${tensor.shape.join(', ')}]`);
    }
    tensor.data[0] = value;
  } else {
    copyTensorData(tensor, value);
  }
}

function formatGradSummary(t: Tensor, decimals = 4, maxItems = 6): string {
  if (t.grad.length === 1) {
    return formatNumber(t.grad[0], decimals);
  }
  const count = Math.min(t.grad.length, maxItems);
  const parts: string[] = [];
  for (let i = 0; i < count; i++) {
    parts.push(formatNumber(t.grad[i], decimals));
  }
  if (t.grad.length > maxItems) {
    parts.push('...');
  }
  return `[${parts.join(', ')}]`;
}

function computeLossAccuracy(lossNode: LossNode, pred: Tensor, target: Tensor): [number, number] {
  if (lossNode.lossKind === 'bce') {
    let correct = 0;
    for (let i = 0; i < pred.data.length; i++) {
      const pClass = pred.data[i] >= 0.5 ? 1 : 0;
      const tClass = target.data[i] >= 0.5 ? 1 : 0;
      if (pClass === tClass) correct += 1;
    }
    return [correct, pred.data.length];
  }
  if (lossNode.lossKind === 'ce') {
    const rows = pred.shape.length === 2 ? pred.shape[0] : 1;
    const cols = pred.shape.length === 2 ? pred.shape[1] : pred.shape[0];
    let correct = 0;
    for (let r = 0; r < rows; r++) {
      const offset = r * cols;
      let pMax = 0;
      let tMax = 0;
      for (let c = 1; c < cols; c++) {
        if (pred.data[offset + c] > pred.data[offset + pMax]) pMax = c;
        if (target.data[offset + c] > target.data[offset + tMax]) tMax = c;
      }
      if (pMax === tMax) correct += 1;
    }
    return [correct, rows];
  }
  // MSE: count predictions within 0.1 absolute tolerance.
  let correct = 0;
  for (let i = 0; i < pred.data.length; i++) {
    if (Math.abs(pred.data[i] - target.data[i]) < 0.1) correct += 1;
  }
  return [correct, pred.data.length];
}

export class GraphRunner {
  readonly graph: ComputeGraph;
  readonly topoOrder: readonly GraphNode[];
  readonly optimizer: Optimizer;

  private readonly nodeMap = new Map<string, GraphNode>();
  private readonly lossNode: LossNode | null;
  private _phase: ExecutionPhase = 'forward';
  private _cursor = 0;
  private _epoch = 0;
  private readonly _traceHistory: StepTrace[] = [];

  constructor(
    graph: ComputeGraph,
    optimizerConfig: OptimizerConfig = { kind: 'adam', lr: 0.05 },
  ) {
    this.graph = graph;
    this.topoOrder = topologicalSort(graph);
    this.optimizer = new Optimizer(optimizerConfig);

    let foundLoss: LossNode | null = null;
    for (const node of this.topoOrder) {
      this.nodeMap.set(node.id, node);
      if (node.kind === 'loss') {
        if (foundLoss !== null) {
          throw new Error(`Graph supports at most one loss node, found '${foundLoss.id}' and '${node.id}'`);
        }
        foundLoss = node;
      }
    }
    this.lossNode = foundLoss;
  }

  get phase(): ExecutionPhase {
    return this._phase;
  }

  get cursor(): number {
    return this._cursor;
  }

  get epoch(): number {
    return this._epoch;
  }

  get stepCount(): number {
    return this.optimizer.stepCount;
  }

  getTraceHistory(): readonly StepTrace[] {
    return this._traceHistory;
  }

  getNode(id: string): GraphNode {
    const node = this.nodeMap.get(id);
    if (!node) throw new Error(`Unknown node '${id}'`);
    return node;
  }

  getOptimizableParams(): OptimizableParam[] {
    const params: OptimizableParam[] = [];
    for (const node of this.topoOrder) {
      if (node.kind === 'param') {
        params.push({ id: node.id, tensor: node.output, frozen: node.frozen });
      } else if (node.kind === 'neuron') {
        for (let i = 0; i < node.inputs.length; i++) {
          params.push({
            id: `${node.id}.${node.inputs[i].weightName ?? `w${i}`}`,
            tensor: node.inputs[i].weight,
            frozen: node.frozen,
          });
        }
        params.push({ id: `${node.id}.b`, tensor: node.bias, frozen: node.frozen });
      }
    }
    return params;
  }

  zeroGrad(): void {
    for (const node of this.topoOrder) {
      zeroGrad(node.output);
      if (node.kind === 'neuron') {
        for (const inp of node.inputs) {
          zeroGrad(inp.weight);
        }
        zeroGrad(node.bias);
      } else if (node.kind === 'loss' && !node.targetId) {
        zeroGrad(node.target);
      }
    }
  }

  private getTargetTensor(lossNode: LossNode): Tensor {
    return lossNode.targetId ? this.getNode(lossNode.targetId).output : lossNode.target;
  }

  private loadSample(sample: DatasetSample, requireTarget: boolean): void {
    for (const [name, value] of Object.entries(sample.inputs)) {
      const node = this.nodeMap.get(name);
      if (!node || node.kind !== 'input') {
        throw new Error(`Sample input '${name}' does not match any input node`);
      }
      assignTensorValue(node.output, value, name);
    }

    if (sample.target !== undefined) {
      if (!this.lossNode) {
        throw new Error('Sample provides target, but graph has no loss node');
      }
      const targetTensor = this.getTargetTensor(this.lossNode);
      assignTensorValue(targetTensor, sample.target, 'target');
    } else if (requireTarget && this.lossNode && !this.lossNode.targetId) {
      throw new Error(`Loss node '${this.lossNode.id}' requires sample.target`);
    }
  }

  resetMicroStep(sample: DatasetSample): void {
    this.loadSample(sample, true);
    this.zeroGrad();
    this._phase = 'forward';
    this._cursor = 0;
    this._traceHistory.length = 0;
  }

  private runNodeForward(node: GraphNode): StepTrace {
    switch (node.kind) {
      case 'input':
      case 'const':
      case 'param': {
        const val = formatTensorSummary(node.output, 4);
        return {
          nodeId: node.id,
          phase: 'forward',
          formulaSymbolic: node.id,
          formulaSubstituted: `${node.id} = ${val}`,
          outputSummary: val,
          hasNaN: dataHasNaN(node.output),
        };
      }
      case 'neuron': {
        const srcTensors = node.inputs.map((inp) => this.getNode(inp.sourceId).output);
        const weights = node.inputs.map((inp) => inp.weight);
        const z = neuronForward(srcTensors, weights, node.bias, node.activation, node.output);
        node.preActivation = z;

        const symTerms = node.inputs.map(
          (inp, i) => `${inp.weightName ?? `w${i}`}*${inp.sourceId}`,
        );
        symTerms.push('b');
        const subTerms = node.inputs.map(
          (inp, i) =>
            `${formatNumber(inp.weight.data[0], 2)}*${formatNumber(srcTensors[i].data[0], 2)}`,
        );
        subTerms.push(formatNumber(node.bias.data[0], 2));

        const weightNaN = weights.some((w) => dataHasNaN(w)) || dataHasNaN(node.bias);
        return {
          nodeId: node.id,
          phase: 'forward',
          formulaSymbolic: `${node.activation}(${symTerms.join(' + ')})`,
          formulaSubstituted: `${node.activation}(${subTerms.join(' + ')})`,
          preActivation: z,
          outputSummary: formatTensorSummary(node.output, 4),
          hasNaN: Number.isNaN(z) || dataHasNaN(node.output) || weightNaN,
        };
      }
      case 'op': {
        const inputs = node.inputIds.map((id) => this.getNode(id).output);
        atomicOpForward(node.op, inputs, node.output);
        const subArgs = inputs.map((t) => formatTensorSummary(t, 2));
        return {
          nodeId: node.id,
          phase: 'forward',
          formulaSymbolic: `${node.op}(${node.inputIds.join(', ')})`,
          formulaSubstituted: `${node.op}(${subArgs.join(', ')})`,
          outputSummary: formatTensorSummary(node.output, 4),
          hasNaN: dataHasNaN(node.output) || inputs.some((t) => dataHasNaN(t)),
        };
      }
      case 'loss': {
        const pred = this.getNode(node.predId).output;
        const target = this.getTargetTensor(node);
        lossForward(node.lossKind, pred, target, node.output);
        const targetLabel = node.targetId ?? 'target';
        return {
          nodeId: node.id,
          phase: 'forward',
          formulaSymbolic: `${node.lossKind}(${node.predId}, ${targetLabel})`,
          formulaSubstituted: `${node.lossKind}(${formatTensorSummary(pred, 2)}, ${formatTensorSummary(target, 2)})`,
          outputSummary: formatTensorSummary(node.output, 4),
          hasNaN: dataHasNaN(node.output) || dataHasNaN(pred) || dataHasNaN(target),
        };
      }
    }
  }

  private runNodeBackward(node: GraphNode): StepTrace {
    switch (node.kind) {
      case 'input':
      case 'const':
      case 'param': {
        const gradVal = formatGradSummary(node.output, 4);
        return {
          nodeId: node.id,
          phase: 'backward',
          formulaSymbolic: `dL/d${node.id}`,
          formulaSubstituted: `dL/d${node.id} = ${gradVal}`,
          outputSummary: formatTensorSummary(node.output, 4),
          gradSummary: `dL/dout=${gradVal}`,
          hasNaN: gradHasNaN(node.output),
        };
      }
      case 'neuron': {
        const srcTensors = node.inputs.map((inp) => this.getNode(inp.sourceId).output);
        const weights = node.inputs.map((inp) => inp.weight);
        const dLdy = node.output.grad[0];
        const actDeriv = activateDerivative(node.activation, node.preActivation);
        const dLdz = dLdy * actDeriv;

        const prevWeightGrads = weights.map((w) => w.grad[0]);
        const prevBiasGrad = node.bias.grad[0];
        neuronBackward(srcTensors, weights, node.bias, node.activation, node.preActivation, node.output);

        const gradParts = [`dL/dout=${formatNumber(dLdy, 4)}`];
        for (let i = 0; i < node.inputs.length; i++) {
          const wName = node.inputs[i].weightName ?? `w${i}`;
          const localGrad = weights[i].grad[0] - prevWeightGrads[i];
          gradParts.push(`dL/d${wName}=${formatNumber(localGrad, 4)}`);
        }
        gradParts.push(`dL/db=${formatNumber(node.bias.grad[0] - prevBiasGrad, 4)}`);

        const hasNaN =
          Number.isNaN(dLdz) ||
          gradHasNaN(node.output) ||
          gradHasNaN(node.bias) ||
          weights.some((w) => gradHasNaN(w)) ||
          srcTensors.some((t) => gradHasNaN(t));

        return {
          nodeId: node.id,
          phase: 'backward',
          formulaSymbolic: `dL/dz = dL/d${node.id} * ${node.activation}'(z)`,
          formulaSubstituted: `dL/dz = ${formatNumber(dLdy, 4)} * ${formatNumber(actDeriv, 4)} = ${formatNumber(dLdz, 4)}`,
          preActivation: node.preActivation,
          outputSummary: formatTensorSummary(node.output, 4),
          gradSummary: gradParts.join(', '),
          hasNaN,
        };
      }
      case 'op': {
        const inputs = node.inputIds.map((id) => this.getNode(id).output);
        atomicOpBackward(node.op, inputs, node.output);
        const gradParts = [`dL/dout=${formatGradSummary(node.output, 4)}`];
        for (let i = 0; i < inputs.length; i++) {
          gradParts.push(`dL/d${node.inputIds[i]}=${formatGradSummary(inputs[i], 4)}`);
        }
        return {
          nodeId: node.id,
          phase: 'backward',
          formulaSymbolic: `d(${node.op})/d(${node.inputIds.join(', ')})`,
          formulaSubstituted: gradParts.join(', '),
          outputSummary: formatTensorSummary(node.output, 4),
          gradSummary: gradParts.join(', '),
          hasNaN: gradHasNaN(node.output) || inputs.some((t) => gradHasNaN(t)),
        };
      }
      case 'loss': {
        const pred = this.getNode(node.predId).output;
        const target = this.getTargetTensor(node);
        lossBackward(node.lossKind, pred, target, node.output);
        const dPred = formatGradSummary(pred, 4);
        const gradSummary = `dL/dout=${formatGradSummary(node.output, 4)}, dL/d${node.predId}=${dPred}`;
        return {
          nodeId: node.id,
          phase: 'backward',
          formulaSymbolic: `d${node.lossKind}/d${node.predId}`,
          formulaSubstituted: `dL/d${node.predId} = ${dPred}`,
          outputSummary: formatTensorSummary(node.output, 4),
          gradSummary,
          hasNaN: gradHasNaN(node.output) || gradHasNaN(pred),
        };
      }
    }
  }

  stepNextNode(): StepTrace | null {
    if (this._phase === 'done') {
      return null;
    }
    if (this._phase === 'backward') {
      return this.stepPrevGrad();
    }

    const node = this.topoOrder[this._cursor];
    const trace = this.runNodeForward(node);
    this._traceHistory.push(trace);
    this._cursor += 1;

    if (this._cursor >= this.topoOrder.length) {
      if (this.lossNode) {
        this.lossNode.output.grad[0] = 1;
        this._phase = 'backward';
        this._cursor = this.topoOrder.length - 1;
      } else {
        this._phase = 'done';
      }
    }
    return trace;
  }

  stepPrevGrad(): StepTrace | null {
    if (this._phase !== 'backward' || this._cursor < 0) {
      this._phase = 'done';
      return null;
    }

    const node = this.topoOrder[this._cursor];
    const trace = this.runNodeBackward(node);
    this._traceHistory.push(trace);
    this._cursor -= 1;

    if (this._cursor < 0) {
      this._phase = 'done';
    }
    return trace;
  }

  applyOptimizerStep(): number {
    return this.optimizer.step(this.getOptimizableParams());
  }

  forward(sample: DatasetSample): number | null {
    this.loadSample(sample, this.lossNode !== null);
    for (const node of this.topoOrder) {
      this.runNodeForward(node);
    }
    return this.lossNode ? this.lossNode.output.data[0] : null;
  }

  backward(): void {
    if (!this.lossNode) {
      throw new Error('Cannot run backward pass without a loss node');
    }
    this.lossNode.output.grad[0] = 1;
    for (let i = this.topoOrder.length - 1; i >= 0; i--) {
      this.runNodeBackward(this.topoOrder[i]);
    }
  }

  predict(inputs: DatasetSample['inputs'], outputId?: string): Float32Array {
    this.loadSample({ inputs }, false);
    for (const node of this.topoOrder) {
      if (node.kind === 'loss') continue;
      this.runNodeForward(node);
    }
    const targetId =
      outputId ?? this.graph.query?.outputs[0] ?? this.lossNode?.predId;
    if (!targetId) {
      throw new Error('Cannot determine output node for predict()');
    }
    return new Float32Array(this.getNode(targetId).output.data);
  }

  trainEpoch(samples: readonly DatasetSample[]): EpochMetrics {
    if (samples.length === 0) {
      throw new Error('trainEpoch requires at least one sample');
    }
    if (!this.lossNode) {
      throw new Error('trainEpoch requires a loss node');
    }

    const params = this.getOptimizableParams();
    const gradAccum = new Map<string, Float32Array>();
    for (const param of params) {
      gradAccum.set(param.id, new Float32Array(param.tensor.grad.length));
    }

    let totalLoss = 0;
    let totalCorrect = 0;
    let totalCount = 0;

    for (let s = 0; s < samples.length; s++) {
      this.zeroGrad();
      const lossVal = this.forward(samples[s]) ?? 0;
      totalLoss += lossVal;

      const pred = this.getNode(this.lossNode.predId).output;
      const target = this.getTargetTensor(this.lossNode);
      const [correct, count] = computeLossAccuracy(this.lossNode, pred, target);
      totalCorrect += correct;
      totalCount += count;

      this.backward();

      for (const param of params) {
        if (param.frozen) continue;
        const acc = gradAccum.get(param.id)!;
        const grad = param.tensor.grad;
        for (let i = 0; i < grad.length; i++) {
          acc[i] += grad[i];
        }
      }
    }

    // Divide accumulated parameter gradients by batch size before L2 clipping.
    this.zeroGrad();
    const invBatch = 1 / samples.length;
    for (const param of params) {
      if (param.frozen) continue;
      const acc = gradAccum.get(param.id)!;
      const grad = param.tensor.grad;
      for (let i = 0; i < grad.length; i++) {
        grad[i] = acc[i] * invBatch;
      }
    }

    this.applyOptimizerStep();
    this._epoch += 1;

    return {
      avgLoss: totalLoss / samples.length,
      accuracy: totalCount > 0 ? totalCorrect / totalCount : 0,
    };
  }
}
