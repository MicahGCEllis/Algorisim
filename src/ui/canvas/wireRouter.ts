import { type ComputeGraph, type GraphNode, type NodePosition } from '../../engine/graph';

export const GRID_SIZE = 20;
export const NODE_WIDTH = 120;
export const NODE_HEIGHT = 56;
export const PORT_RADIUS = 4.5;

export interface Point {
  x: number;
  y: number;
}

export interface RouteOptions {
  channelIndex?: number;
  channelCount?: number;
  minStub?: number;
  laneStep?: number;
  detourOffset?: number;
}

export interface RoutedWire {
  id: string;
  sourceId: string;
  targetId: string;
  targetPortIndex: number;
  totalTargetPorts: number;
  kind: 'neuron' | 'op' | 'loss-pred' | 'loss-target';
  weightIndex?: number;
  weight?: number;
  from: Point;
  to: Point;
  points: Point[];
  svgPath: string;
  labelPos: Point;
  weightLabelPos: Point;
}

export function snapToGrid(value: number, gridSize = GRID_SIZE): number {
  return Math.round(value / gridSize) * gridSize;
}

export function getNodeInputCount(node: GraphNode): number {
  switch (node.kind) {
    case 'input':
    case 'const':
    case 'param':
      return 0;
    case 'neuron':
      return node.inputs.length;
    case 'op':
      return node.inputIds.length;
    case 'loss':
      return node.targetId ? 2 : 1;
  }
}

export function getOutputPortPosition(pos: NodePosition): Point {
  return {
    x: pos.x + NODE_WIDTH,
    y: pos.y + NODE_HEIGHT / 2,
  };
}

export function getInputPortPosition(
  pos: NodePosition,
  portIndex: number,
  totalPorts: number,
): Point {
  const safeTotal = Math.max(1, totalPorts);
  const clampedIdx = Math.max(0, Math.min(portIndex, safeTotal - 1));
  return {
    x: pos.x,
    y: pos.y + ((clampedIdx + 1) / (safeTotal + 1)) * NODE_HEIGHT,
  };
}

function clamp(value: number, min: number, max: number): number {
  if (max < min) return (min + max) / 2;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

function simplifyOrthogonalPoints(raw: Point[]): Point[] {
  const deduped: Point[] = [];
  for (const pt of raw) {
    const prev = deduped[deduped.length - 1];
    if (!prev || Math.abs(prev.x - pt.x) > 0.01 || Math.abs(prev.y - pt.y) > 0.01) {
      deduped.push({ x: pt.x, y: pt.y });
    }
  }
  if (deduped.length <= 2) return deduped;

  const out: Point[] = [deduped[0]];
  for (let i = 1; i < deduped.length - 1; i++) {
    const prev = out[out.length - 1];
    const curr = deduped[i];
    const next = deduped[i + 1];
    const sameX = Math.abs(prev.x - curr.x) <= 0.01 && Math.abs(curr.x - next.x) <= 0.01;
    const sameY = Math.abs(prev.y - curr.y) <= 0.01 && Math.abs(curr.y - next.y) <= 0.01;
    if (!sameX && !sameY) {
      out.push(curr);
    }
  }
  out.push(deduped[deduped.length - 1]);
  return out;
}

/**
 * Returns true if every consecutive segment in `points` is strictly horizontal or vertical.
 */
export function isStrictlyOrthogonal(points: readonly Point[], epsilon = 0.05): boolean {
  if (points.length < 2) return true;
  for (let i = 0; i < points.length - 1; i++) {
    const dx = Math.abs(points[i + 1].x - points[i].x);
    const dy = Math.abs(points[i + 1].y - points[i].y);
    if (dx > epsilon && dy > epsilon) {
      return false;
    }
  }
  return true;
}

/**
 * Routes a strictly 90-degree orthogonal Manhattan polyline from `from` to `to`.
 * Parallel wires between nearby columns are spread across separated vertical channels.
 */
export function routeOrthogonalWire(
  from: Point,
  to: Point,
  options?: RouteOptions,
): Point[] {
  const channelIndex = options?.channelIndex ?? 0;
  const channelCount = Math.max(1, options?.channelCount ?? 1);
  const minStub = options?.minStub ?? 20;
  const laneStep = options?.laneStep ?? 12;
  const detourOffset = options?.detourOffset ?? 0;

  if (Math.abs(from.y - to.y) <= 0.5 && to.x >= from.x + 12) {
    return simplifyOrthogonalPoints([from, { x: to.x, y: from.y }]);
  }

  const channelShift = (channelIndex - (channelCount - 1) / 2) * laneStep;

  if (to.x >= from.x + minStub * 1.5) {
    const midBase = (from.x + to.x) / 2;
    const minX = from.x + Math.min(minStub, (to.x - from.x) * 0.35);
    const maxX = to.x - Math.min(minStub, (to.x - from.x) * 0.35);
    const midX = clamp(midBase + channelShift, minX, maxX);
    return simplifyOrthogonalPoints([
      from,
      { x: midX, y: from.y },
      { x: midX, y: to.y },
      to,
    ]);
  }

  // Backward or tightly stacked vertical routing: exit right, detour above/below, enter left.
  const rightX = from.x + minStub;
  const leftX = to.x - minStub;
  const routeAbove = from.y <= to.y;
  const detourPad = 48 + Math.abs(channelShift) + detourOffset;
  const routeY = routeAbove
    ? Math.min(from.y, to.y) - detourPad
    : Math.max(from.y, to.y) + detourPad;

  return simplifyOrthogonalPoints([
    from,
    { x: rightX, y: from.y },
    { x: rightX, y: routeY },
    { x: leftX, y: routeY },
    { x: leftX, y: to.y },
    to,
  ]);
}

export function pointsToSvgPath(points: readonly Point[]): string {
  if (points.length === 0) return '';
  let d = `M ${round2(points[0].x)} ${round2(points[0].y)}`;
  for (let i = 1; i < points.length; i++) {
    d += ` L ${round2(points[i].x)} ${round2(points[i].y)}`;
  }
  return d;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

export function getWireMidpoint(points: readonly Point[]): Point {
  if (points.length === 0) return { x: 0, y: 0 };
  if (points.length === 1) return { ...points[0] };

  let totalLen = 0;
  const segLens: number[] = [];
  for (let i = 0; i < points.length - 1; i++) {
    const len =
      Math.abs(points[i + 1].x - points[i].x) + Math.abs(points[i + 1].y - points[i].y);
    segLens.push(len);
    totalLen += len;
  }

  const target = totalLen / 2;
  let walked = 0;
  for (let i = 0; i < segLens.length; i++) {
    const len = segLens[i];
    if (walked + len >= target && len > 0) {
      const t = (target - walked) / len;
      return {
        x: points[i].x + (points[i + 1].x - points[i].x) * t,
        y: points[i].y + (points[i + 1].y - points[i].y) * t,
      };
    }
    walked += len;
  }
  return { ...points[points.length - 1] };
}

/**
 * Places a compact weight/tag pill on the final horizontal entry segment approaching `target`.
 */
export function getWireEntryLabelPosition(points: readonly Point[]): Point {
  if (points.length < 2) return points[0] ?? { x: 0, y: 0 };
  const last = points[points.length - 1];
  const prev = points[points.length - 2];
  const horizLen = Math.abs(last.x - prev.x);
  if (Math.abs(last.y - prev.y) <= 0.5 && horizLen >= 34) {
    return { x: last.x - Math.min(26, horizLen * 0.45), y: last.y };
  }
  return getWireMidpoint(points);
}

export function makeWireId(
  sourceId: string,
  targetId: string,
  targetPortIndex: number,
): string {
  return `${sourceId}->${targetId}:${targetPortIndex}`;
}

interface RawEdge {
  id: string;
  sourceId: string;
  targetId: string;
  targetPortIndex: number;
  totalTargetPorts: number;
  kind: RoutedWire['kind'];
  weightIndex?: number;
  weight?: number;
}

/**
 * Extracts and orthogonally routes every wire in a compute graph using provided node positions.
 * Groups wires sharing the same horizontal gap so vertical channels stay cleanly separated.
 */
export function buildGraphWires(
  graph: ComputeGraph,
  positions: Record<string, NodePosition>,
): RoutedWire[] {
  const edges: RawEdge[] = [];

  for (const node of graph.nodes) {
    if (node.kind === 'neuron') {
      const total = node.inputs.length;
      for (let i = 0; i < total; i++) {
        const inp = node.inputs[i];
        edges.push({
          id: makeWireId(inp.sourceId, node.id, i),
          sourceId: inp.sourceId,
          targetId: node.id,
          targetPortIndex: i,
          totalTargetPorts: total,
          kind: 'neuron',
          weightIndex: i,
          weight: inp.weight.data[0],
        });
      }
    } else if (node.kind === 'op') {
      const total = node.inputIds.length;
      for (let i = 0; i < total; i++) {
        const srcId = node.inputIds[i];
        edges.push({
          id: makeWireId(srcId, node.id, i),
          sourceId: srcId,
          targetId: node.id,
          targetPortIndex: i,
          totalTargetPorts: total,
          kind: 'op',
        });
      }
    } else if (node.kind === 'loss') {
      const total = node.targetId ? 2 : 1;
      edges.push({
        id: makeWireId(node.predId, node.id, 0),
        sourceId: node.predId,
        targetId: node.id,
        targetPortIndex: 0,
        totalTargetPorts: total,
        kind: 'loss-pred',
      });
      if (node.targetId) {
        edges.push({
          id: makeWireId(node.targetId, node.id, 1),
          sourceId: node.targetId,
          targetId: node.id,
          targetPortIndex: 1,
          totalTargetPorts: total,
          kind: 'loss-target',
        });
      }
    }
  }

  // Group edges sharing the same approximate horizontal gap so parallel tracks don't overlap.
  const channelGroups = new Map<string, RawEdge[]>();
  for (const edge of edges) {
    const srcPos = positions[edge.sourceId];
    const dstPos = positions[edge.targetId];
    if (!srcPos || !dstPos) continue;
    const fromX = srcPos.x + NODE_WIDTH;
    const toX = dstPos.x;
    const bucketKey = `${Math.round(fromX / 40)}:${Math.round(toX / 40)}`;
    const group = channelGroups.get(bucketKey);
    if (group) {
      group.push(edge);
    } else {
      channelGroups.set(bucketKey, [edge]);
    }
  }

  const slotMap = new Map<string, { index: number; count: number }>();
  for (const group of channelGroups.values()) {
    group.sort((a, b) => {
      const ya = positions[a.sourceId]?.y ?? 0;
      const yb = positions[b.sourceId]?.y ?? 0;
      if (ya !== yb) return ya - yb;
      const ta = positions[a.targetId]?.y ?? 0;
      const tb = positions[b.targetId]?.y ?? 0;
      if (ta !== tb) return ta - tb;
      return a.targetPortIndex - b.targetPortIndex;
    });
    for (let i = 0; i < group.length; i++) {
      slotMap.set(group[i].id, { index: i, count: group.length });
    }
  }

  const routed: RoutedWire[] = [];
  for (const edge of edges) {
    const srcPos = positions[edge.sourceId];
    const dstPos = positions[edge.targetId];
    if (!srcPos || !dstPos) continue;
    const from = getOutputPortPosition(srcPos);
    const to = getInputPortPosition(dstPos, edge.targetPortIndex, edge.totalTargetPorts);
    const slot = slotMap.get(edge.id) ?? { index: 0, count: 1 };
    const laneStep = slot.count > 4 ? 9 : 12;
    const points = routeOrthogonalWire(from, to, {
      channelIndex: slot.index,
      channelCount: slot.count,
      laneStep,
    });
    routed.push({
      ...edge,
      from,
      to,
      points,
      svgPath: pointsToSvgPath(points),
      labelPos: getWireMidpoint(points),
      weightLabelPos: getWireEntryLabelPosition(points),
    });
  }

  return routed;
}
