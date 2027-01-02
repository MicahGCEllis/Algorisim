import {
  type ComputeGraph,
  type GraphNode,
  type NodePosition,
  topologicalSort,
} from '../engine/graph';

export interface LayoutOptions {
  nodeWidth?: number;
  nodeHeight?: number;
  columnGap?: number;
  rowGap?: number;
  marginX?: number;
  marginY?: number;
  respectManualPositions?: boolean;
}

export const DEFAULT_LAYOUT_OPTIONS: Required<LayoutOptions> = {
  nodeWidth: 120,
  nodeHeight: 56,
  columnGap: 100,
  rowGap: 44,
  marginX: 80,
  marginY: 60,
  respectManualPositions: true,
};

function getDependencyIds(node: GraphNode): string[] {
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
 * Returns true if two top-left positioned node bounding boxes overlap
 * (or come closer than `minGap` on both axes).
 */
export function nodesOverlap(
  a: NodePosition,
  b: NodePosition,
  nodeWidth = DEFAULT_LAYOUT_OPTIONS.nodeWidth,
  nodeHeight = DEFAULT_LAYOUT_OPTIONS.nodeHeight,
  minGap = 0,
): boolean {
  const dx = Math.abs(a.x - b.x);
  const dy = Math.abs(a.y - b.y);
  return dx < nodeWidth + minGap && dy < nodeHeight + minGap;
}

/**
 * Computes deterministic left-to-right column `(x, y)` top-left coordinates
 * grouped by topological depth. Preserves declaration order within each column
 * and respects existing `node.pos` coordinates when `respectManualPositions` is true.
 */
export function computeLayout(
  graph: ComputeGraph,
  options?: LayoutOptions,
): Record<string, NodePosition> {
  const cfg: Required<LayoutOptions> = {
    nodeWidth: options?.nodeWidth ?? DEFAULT_LAYOUT_OPTIONS.nodeWidth,
    nodeHeight: options?.nodeHeight ?? DEFAULT_LAYOUT_OPTIONS.nodeHeight,
    columnGap: options?.columnGap ?? DEFAULT_LAYOUT_OPTIONS.columnGap,
    rowGap: options?.rowGap ?? DEFAULT_LAYOUT_OPTIONS.rowGap,
    marginX: options?.marginX ?? DEFAULT_LAYOUT_OPTIONS.marginX,
    marginY: options?.marginY ?? DEFAULT_LAYOUT_OPTIONS.marginY,
    respectManualPositions:
      options?.respectManualPositions ?? DEFAULT_LAYOUT_OPTIONS.respectManualPositions,
  };

  const topo = topologicalSort(graph);
  if (topo.length === 0) {
    return {};
  }

  const declIndex = new Map<string, number>();
  for (let i = 0; i < graph.nodes.length; i++) {
    declIndex.set(graph.nodes[i].id, i);
  }

  const depthMap = new Map<string, number>();
  let maxDepth = 0;
  for (const node of topo) {
    const deps = getDependencyIds(node);
    let depth = 0;
    for (const depId of deps) {
      const depDepth = depthMap.get(depId) ?? 0;
      if (depDepth + 1 > depth) {
        depth = depDepth + 1;
      }
    }
    depthMap.set(node.id, depth);
    if (depth > maxDepth) {
      maxDepth = depth;
    }
  }

  const columns: GraphNode[][] = Array.from({ length: maxDepth + 1 }, () => []);
  for (const node of topo) {
    columns[depthMap.get(node.id)!].push(node);
  }

  let maxColSize = 0;
  for (const col of columns) {
    col.sort((a, b) => declIndex.get(a.id)! - declIndex.get(b.id)!);
    if (col.length > maxColSize) {
      maxColSize = col.length;
    }
  }

  const columnPitch = cfg.nodeWidth + cfg.columnGap;
  const rowPitch = cfg.nodeHeight + cfg.rowGap;
  const maxColHeight = maxColSize * cfg.nodeHeight + Math.max(0, maxColSize - 1) * cfg.rowGap;

  const positions: Record<string, NodePosition> = {};
  const lockedPositions: NodePosition[] = [];

  if (cfg.respectManualPositions) {
    for (const node of graph.nodes) {
      if (node.pos) {
        const manualPos: NodePosition = { x: node.pos.x, y: node.pos.y };
        positions[node.id] = manualPos;
        lockedPositions.push(manualPos);
      }
    }
  }

  const placedAutoPositions: NodePosition[] = [];

  for (let depth = 0; depth < columns.length; depth++) {
    const col = columns[depth];
    const colHeight = col.length * cfg.nodeHeight + Math.max(0, col.length - 1) * cfg.rowGap;
    const startY = cfg.marginY + (maxColHeight - colHeight) / 2;
    const x = cfg.marginX + depth * columnPitch;

    for (let row = 0; row < col.length; row++) {
      const node = col[row];
      if (cfg.respectManualPositions && node.pos) {
        continue;
      }
      const candidate: NodePosition = {
        x,
        y: startY + row * rowPitch,
      };
      // Nudge downward deterministically if an auto-placed node collides with a manual
      // position or an already-placed auto node shifted into this slot.
      while (
        lockedPositions.some((p) => nodesOverlap(candidate, p, cfg.nodeWidth, cfg.nodeHeight)) ||
        placedAutoPositions.some((p) => nodesOverlap(candidate, p, cfg.nodeWidth, cfg.nodeHeight))
      ) {
        candidate.y += rowPitch;
      }
      positions[node.id] = candidate;
      placedAutoPositions.push(candidate);
    }
  }

  return positions;
}

/**
 * Computes layout positions and writes them onto each node's `pos` field.
 * Preserves existing manual `node.pos` coordinates when `respectManualPositions` is true.
 */
export function applyLayout(graph: ComputeGraph, options?: LayoutOptions): ComputeGraph {
  const positions = computeLayout(graph, options);
  for (const node of graph.nodes) {
    const pos = positions[node.id];
    if (pos) {
      node.pos = { x: pos.x, y: pos.y };
    }
  }
  return graph;
}
