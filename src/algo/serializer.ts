import {
  type ComputeGraph,
  type GraphNode,
  type LossNode,
  type NodePosition,
} from '../engine/graph';
import { type OptimizerConfig } from '../engine/optimizer';
import { type AlgoDocument } from './parser';

export interface SerializeAlgoOptions {
  /**
   * Controls `@(x,y)` position suffixes:
   * - `undefined` (default): preserve `@(x,y)` on lines that originally had it
   * - `true`: emit `@(x,y)` for every node that has `pos`
   * - `false`: omit all `@(x,y)` suffixes
   */
  includePositions?: boolean;
  /** Optional optimizer override when serializing a bare ComputeGraph. */
  optimizer?: OptimizerConfig;
}

function isAlgoDocument(value: AlgoDocument | ComputeGraph): value is AlgoDocument {
  return 'lines' in value && 'graph' in value && 'optimizer' in value;
}

/**
 * Formats a finite float for `.algo` output using up to 4 decimal places
 * (trimmed to at least 2 decimal places so `0.7` -> `0.70`, `0.1234` -> `0.1234`).
 * Rejects NaN and Infinity to prevent corrupting saved blueprints.
 */
export function formatAlgoFloat(value: number, label = 'value'): string {
  if (!Number.isFinite(value)) {
    throw new Error(`Cannot serialize non-finite ${label}: ${value}`);
  }
  const normalized = Math.abs(value) < 0.00005 ? 0 : value;
  const fixed = normalized.toFixed(4);
  const trimmed = fixed.replace(/(\.\d{2}\d*?)0+$/, '$1');
  return trimmed === '-0.00' ? '0.00' : trimmed;
}

function formatPosSuffix(pos: NodePosition | undefined, emit: boolean): string {
  if (!emit || !pos) return '';
  const x = formatCoord(pos.x, 'x coordinate');
  const y = formatCoord(pos.y, 'y coordinate');
  return ` @(${x},${y})`;
}

function formatCoord(value: number, label: string): string {
  if (!Number.isFinite(value)) {
    throw new Error(`Cannot serialize non-finite ${label}: ${value}`);
  }
  if (Math.abs(value) < 0.00005) return '0';
  if (Number.isInteger(value)) return String(value);
  return value.toFixed(2).replace(/\.?0+$/, '');
}

function formatNodeLine(node: GraphNode, emitPos: boolean): string {
  const posSuffix = formatPosSuffix(node.pos, emitPos);
  switch (node.kind) {
    case 'input': {
      if (node.output.shape.length > 0) {
        return `in ${node.id} [${node.output.shape.join(', ')}]${posSuffix}`;
      }
      return `in ${node.id}${posSuffix}`;
    }
    case 'const': {
      return `const ${node.id} = ${formatAlgoFloat(node.output.data[0], `const '${node.id}'`)}${posSuffix}`;
    }
    case 'param': {
      const vals: string[] = [];
      for (let i = 0; i < node.output.data.length; i++) {
        vals.push(formatAlgoFloat(node.output.data[i], `param '${node.id}'[${i}]`));
      }
      const frozenSuffix = node.frozen ? ' frozen' : '';
      return `param ${node.id} [${node.output.shape.join(', ')}] = [${vals.join(', ')}]${frozenSuffix}${posSuffix}`;
    }
    case 'neuron': {
      const conns = node.inputs.map((inp, i) => {
        const w = formatAlgoFloat(inp.weight.data[0], `weight '${node.id}.w${i}'`);
        return `${inp.sourceId}[${w}]`;
      });
      const bias = formatAlgoFloat(node.bias.data[0], `bias '${node.id}'`);
      const frozenSuffix = node.frozen ? ' frozen' : '';
      return `node ${node.id} = ${node.activation} | ${conns.join(' ')} | bias ${bias}${frozenSuffix}${posSuffix}`;
    }
    case 'op': {
      return `op ${node.id} = ${node.op}(${node.inputIds.join(', ')})${posSuffix}`;
    }
    case 'loss': {
      const targetLabel = node.targetId ?? 'target';
      return `loss ${node.lossKind}(${node.predId}, ${targetLabel})${posSuffix}`;
    }
  }
}

function formatOptimizerLine(optimizer: OptimizerConfig): string {
  const lr = formatAlgoFloat(optimizer.lr, 'optimizer lr');
  return `opt ${optimizer.kind}(lr=${lr})`;
}

function serializeBareGraph(graph: ComputeGraph, options?: SerializeAlgoOptions): string {
  if (!graph.view) {
    throw new Error("Cannot serialize ComputeGraph without required 'view' directive");
  }
  const emitPos = options?.includePositions === true;
  const out: string[] = [];
  out.push(`view ${graph.view}`);
  if (graph.dataset) {
    out.push(`dataset ${graph.dataset}`);
  }
  out.push('');

  const inputNodes = graph.nodes.filter((n) => n.kind === 'input');
  const lossNode = graph.nodes.find((n): n is LossNode => n.kind === 'loss');
  const bodyNodes = graph.nodes.filter((n) => n.kind !== 'input' && n.kind !== 'loss');

  const scalarInputsWithoutPos = inputNodes.filter(
    (n) => n.output.shape.length === 0 && !(emitPos && n.pos),
  );
  if (
    scalarInputsWithoutPos.length > 0 &&
    scalarInputsWithoutPos.length === inputNodes.length
  ) {
    out.push(`in ${scalarInputsWithoutPos.map((n) => n.id).join(', ')}`);
  } else {
    for (const inp of inputNodes) {
      out.push(formatNodeLine(inp, emitPos));
    }
  }

  for (const node of bodyNodes) {
    out.push(formatNodeLine(node, emitPos));
  }

  if (lossNode || options?.optimizer || graph.query) {
    out.push('');
  }
  if (lossNode) {
    out.push(formatNodeLine(lossNode, emitPos));
  }
  if (options?.optimizer) {
    out.push(formatOptimizerLine(options.optimizer));
  }
  if (graph.query) {
    out.push(`query ${graph.query.inputs.join(', ')} -> ${graph.query.outputs.join(', ')}`);
  }

  return `${out.join('\n')}\n`;
}

export function serializeAlgo(
  docOrGraph: AlgoDocument | ComputeGraph,
  options?: SerializeAlgoOptions,
): string {
  if (!isAlgoDocument(docOrGraph)) {
    return serializeBareGraph(docOrGraph, options);
  }

  const doc = docOrGraph;
  if (!doc.view) {
    throw new Error("Cannot serialize AlgoDocument without required 'view' directive");
  }

  const nodeMap = new Map<string, GraphNode>();
  for (const node of doc.graph.nodes) {
    nodeMap.set(node.id, node);
  }

  const emittedNodeIds = new Set<string>();
  const out: string[] = [];

  const shouldEmitPos = (hadPos: boolean, node: GraphNode | undefined): boolean => {
    if (options?.includePositions === true) return Boolean(node?.pos);
    if (options?.includePositions === false) return false;
    return hadPos && Boolean(node?.pos);
  };

  let insertedExtraNodes = false;
  const flushExtraNodes = (): void => {
    if (insertedExtraNodes) return;
    insertedExtraNodes = true;
    for (const node of doc.graph.nodes) {
      if (node.kind === 'loss' || emittedNodeIds.has(node.id)) continue;
      const emitPos = options?.includePositions === true && Boolean(node.pos);
      out.push(formatNodeLine(node, emitPos));
      emittedNodeIds.add(node.id);
    }
  };

  for (const meta of doc.lines) {
    switch (meta.kind) {
      case 'blank':
      case 'comment': {
        out.push(meta.raw);
        break;
      }
      case 'view': {
        out.push(`view ${doc.view}`);
        break;
      }
      case 'dataset': {
        if (doc.dataset) {
          out.push(`dataset ${doc.dataset}`);
        }
        break;
      }
      case 'in': {
        const present = meta.ids
          .map((id) => nodeMap.get(id))
          .filter((n): n is GraphNode => n !== undefined && n.kind === 'input');
        if (present.length === 0) break;
        for (const n of present) emittedNodeIds.add(n.id);

        if (present.length === 1) {
          out.push(formatNodeLine(present[0], shouldEmitPos(meta.hadPos, present[0])));
        } else if (options?.includePositions === true && present.some((n) => n.pos)) {
          for (const n of present) {
            out.push(formatNodeLine(n, Boolean(n.pos)));
          }
        } else {
          out.push(`in ${present.map((n) => n.id).join(', ')}`);
        }
        break;
      }
      case 'node':
      case 'const':
      case 'param':
      case 'op': {
        const node = nodeMap.get(meta.id);
        if (!node) break;
        emittedNodeIds.add(node.id);
        out.push(formatNodeLine(node, shouldEmitPos(meta.hadPos, node)));
        break;
      }
      case 'loss': {
        flushExtraNodes();
        const node = nodeMap.get(meta.lossId);
        if (!node || node.kind !== 'loss') break;
        emittedNodeIds.add(node.id);
        out.push(formatNodeLine(node, shouldEmitPos(meta.hadPos, node)));
        break;
      }
      case 'opt': {
        flushExtraNodes();
        out.push(formatOptimizerLine(doc.optimizer));
        break;
      }
      case 'query': {
        flushExtraNodes();
        if (doc.query) {
          out.push(
            `query ${doc.query.inputs.join(', ')} -> ${doc.query.outputs.join(', ')}`,
          );
        }
        break;
      }
    }
  }

  flushExtraNodes();
  return `${out.join('\n')}\n`;
}
