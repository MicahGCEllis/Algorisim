import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { type ComputeGraph, type GraphNode, type NodePosition } from '../../engine/graph';
import { type ActivationKind, type AtomicOpKind } from '../../engine/ops';
import { formatNumber, formatTensorSummary } from '../../engine/tensor';
import { type SelectedWireRef } from '../panels/RightPane';
import { type StudioTool } from '../panels/TopBar';
import {
  GRID_SIZE,
  NODE_HEIGHT,
  NODE_WIDTH,
  PORT_RADIUS,
  buildGraphWires,
  getInputPortPosition,
  getNodeInputCount,
  getOutputPortPosition,
  pointsToSvgPath,
  routeOrthogonalWire,
  snapToGrid,
} from './wireRouter';

export interface SchematicCanvasProps {
  graph: ComputeGraph | null;
  tool: StudioTool;
  selectedNodeId: string | null;
  selectedWire: SelectedWireRef | null;
  activeStepNodeId: string | null;
  activeStepPhase: 'forward' | 'backward' | null;
  fitTrigger: number;
  revision: number;
  statusMessage: { text: string; tone: 'info' | 'error' } | null;
  onSelectNode: (nodeId: string | null) => void;
  onSelectWire: (wire: SelectedWireRef | null) => void;
  onPokeInput: (nodeId: string) => void;
  onMoveNodeCommit: (nodeId: string, pos: NodePosition) => void;
  onConnectWire: (sourceId: string, targetId: string) => void;
}

interface Point2D {
  x: number;
  y: number;
}

interface DragNodeState {
  nodeId: string;
  startWorld: Point2D;
  originPos: NodePosition;
  currentPos: NodePosition;
  moved: boolean;
}

interface PanState {
  startClient: Point2D;
  originPan: Point2D;
}

interface ConnectState {
  sourceId: string;
  from: Point2D;
  cursor: Point2D;
  hoverTargetId: string | null;
}

const MIN_ZOOM = 0.35;
const MAX_ZOOM = 2.2;

function getSignalColor(value: number): string {
  if (Number.isNaN(value)) return 'var(--sig-nan)';
  if (value > 0.01) return 'var(--sig-pos)';
  if (value < -0.01) return 'var(--sig-neg)';
  return 'var(--sig-zero)';
}

function getWireStrokeWidth(value: number, selected: boolean): number {
  const base = selected ? 3.2 : 1.7 + Math.min(1.4, Math.abs(value) * 0.65);
  return Number.isFinite(base) ? base : 2.2;
}

function getOpGlyph(op: AtomicOpKind): string {
  switch (op) {
    case 'add':
      return '+';
    case 'sub':
      return '−';
    case 'mul':
      return '×';
    case 'div':
      return '÷';
    case 'matmul':
      return '@';
    case 'square':
      return 'x²';
    case 'sqrt':
      return '√';
    case 'sum':
      return 'Σ';
    case 'mean':
      return 'μ';
    case 'relu':
      return 'ReLU';
    case 'sigmoid':
      return 'σ';
    case 'tanh':
      return 'tanh';
    case 'gelu':
      return 'GELU';
    case 'linear':
      return 'id';
  }
}

/** Compact procedural activation curve glyph drawn inside neuron blocks. */
function ActivationCurveGlyph({ kind }: { kind: ActivationKind }) {
  let d = 'M 1 11 L 15 1'; // linear
  if (kind === 'relu') {
    d = 'M 1 10 L 7 10 L 15 2';
  } else if (kind === 'sigmoid') {
    d = 'M 1 10.5 C 5 10.5 6 1.5 15 1.5';
  } else if (kind === 'tanh') {
    d = 'M 1 10.5 C 5.5 10.5 6 6 8 6 C 10 6 10.5 1.5 15 1.5';
  } else if (kind === 'gelu') {
    d = 'M 1 9.5 C 4 10.8 6 10.2 8 6.5 C 10 3.2 12.5 2 15 1.2';
  }
  return (
    <svg width="16" height="12" viewBox="0 0 16 12" aria-hidden="true">
      <line x1="0" y1="10" x2="16" y2="10" stroke="var(--border-strong)" strokeWidth="0.7" />
      <line x1="8" y1="0" x2="8" y2="12" stroke="var(--border-strong)" strokeWidth="0.7" />
      <path d={d} fill="none" stroke="var(--accent)" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

function getHeaderFill(node: GraphNode): string {
  switch (node.kind) {
    case 'input':
      return 'var(--node-header-in)';
    case 'neuron':
      return 'var(--node-header-neuron)';
    case 'op':
      return 'var(--node-header-op)';
    case 'param':
      return 'var(--node-header-param)';
    case 'const':
      return 'var(--node-header-const)';
    case 'loss':
      return 'var(--node-header-loss)';
  }
}

function getNodeSubtitle(node: GraphNode): string {
  switch (node.kind) {
    case 'input':
      return node.output.shape.length > 0 ? `[${node.output.shape.join('×')}]` : 'IN PIN';
    case 'const':
      return 'CONST';
    case 'param':
      return `PARAM [${node.output.shape.join('×')}]`;
    case 'neuron':
      return `${node.activation} · b ${formatNumber(node.bias.data[0], 2)}`;
    case 'op':
      return `OP ${getOpGlyph(node.op)}`;
    case 'loss':
      return node.targetId
        ? `LOSS ${node.lossKind.toUpperCase()}`
        : `LOSS ${node.lossKind.toUpperCase()} · t=${formatNumber(node.target.data[0], 2)}`;
  }
}

export default function SchematicCanvas({
  graph,
  tool,
  selectedNodeId,
  selectedWire,
  activeStepNodeId,
  activeStepPhase,
  fitTrigger,
  revision,
  statusMessage,
  onSelectNode,
  onSelectWire,
  onPokeInput,
  onMoveNodeCommit,
  onConnectWire,
}: SchematicCanvasProps) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const hasUserAdjustedViewRef = useRef(false);
  const [pan, setPan] = useState<Point2D>({ x: 0, y: 0 });
  const [zoom, setZoom] = useState(1);
  const [dragNode, setDragNode] = useState<DragNodeState | null>(null);
  const [panState, setPanState] = useState<PanState | null>(null);
  const [connectState, setConnectState] = useState<ConnectState | null>(null);
  const [hoveredWireId, setHoveredWireId] = useState<string | null>(null);

  const clientToWorld = useCallback(
    (clientX: number, clientY: number): Point2D => {
      const rect = svgRef.current?.getBoundingClientRect();
      if (!rect) return { x: 0, y: 0 };
      return {
        x: (clientX - rect.left - pan.x) / zoom,
        y: (clientY - rect.top - pan.y) / zoom,
      };
    },
    [pan.x, pan.y, zoom],
  );

  // Merge committed graph positions with live in-progress drag position for 60fps feedback.
  const effectivePositions = useMemo(() => {
    const map: Record<string, NodePosition> = {};
    if (!graph) return map;
    for (const node of graph.nodes) {
      if (dragNode && dragNode.nodeId === node.id) {
        map[node.id] = dragNode.currentPos;
      } else {
        map[node.id] = node.pos ?? { x: 80, y: 60 };
      }
    }
    return map;
  }, [graph, dragNode, revision]);

  const wires = useMemo(() => {
    if (!graph) return [];
    return buildGraphWires(graph, effectivePositions);
  }, [graph, effectivePositions, revision]);

  const nodeMap = useMemo(() => {
    const map = new Map<string, GraphNode>();
    if (!graph) return map;
    for (const n of graph.nodes) map.set(n.id, n);
    return map;
  }, [graph, revision]);

  const fitView = useCallback((explicit = false) => {
    const container = viewportRef.current ?? svgRef.current;
    if (!container || !graph || graph.nodes.length === 0) return;
    const rect = container.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    if (explicit) {
      hasUserAdjustedViewRef.current = false;
    }

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const node of graph.nodes) {
      const p = node.pos ?? { x: 80, y: 60 };
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x + NODE_WIDTH);
      maxY = Math.max(maxY, p.y + NODE_HEIGHT);
    }

    const padX = 52;
    const padY = 44;
    const contentW = Math.max(1, maxX - minX + padX * 2);
    const contentH = Math.max(1, maxY - minY + padY * 2);
    const nextZoom = Math.max(
      MIN_ZOOM,
      Math.min(1.2, Math.min(rect.width / contentW, rect.height / contentH)),
    );
    const centerX = (minX + maxX) / 2;
    const centerY = (minY + maxY) / 2;
    setZoom(nextZoom);
    setPan({
      x: rect.width / 2 - centerX * nextZoom,
      y: rect.height / 2 - centerY * nextZoom,
    });
  }, [graph]);

  useEffect(() => {
    hasUserAdjustedViewRef.current = false;
    const raf = window.requestAnimationFrame(() => fitView(true));
    return () => window.cancelAnimationFrame(raf);
  }, [fitTrigger, fitView]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      if (!hasUserAdjustedViewRef.current) {
        fitView(false);
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [fitView]);

  const handleZoomBy = (factor: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    hasUserAdjustedViewRef.current = true;
    const rect = svg.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    setZoom((prev) => {
      const next = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, prev * factor));
      const worldX = (cx - pan.x) / prev;
      const worldY = (cy - pan.y) / prev;
      setPan({ x: cx - worldX * next, y: cy - worldY * next });
      return next;
    });
  };

  const handleWheel = (e: React.WheelEvent<SVGSVGElement>) => {
    e.preventDefault();
    hasUserAdjustedViewRef.current = true;
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.1 : 0.9;
    const nextZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, zoom * factor));
    const worldX = (mx - pan.x) / zoom;
    const worldY = (my - pan.y) / zoom;
    setZoom(nextZoom);
    setPan({ x: mx - worldX * nextZoom, y: my - worldY * nextZoom });
  };

  const findConnectTarget = useCallback(
    (worldPt: Point2D, sourceId: string): string | null => {
      if (!graph) return null;
      for (let i = graph.nodes.length - 1; i >= 0; i--) {
        const node = graph.nodes[i];
        if (node.id === sourceId) continue;
        if (node.kind === 'input' || node.kind === 'const' || node.kind === 'param') continue;
        const pos = effectivePositions[node.id];
        if (!pos) continue;
        const pad = 12;
        if (
          worldPt.x >= pos.x - pad &&
          worldPt.x <= pos.x + NODE_WIDTH + 4 &&
          worldPt.y >= pos.y - 6 &&
          worldPt.y <= pos.y + NODE_HEIGHT + 6
        ) {
          return node.id;
        }
      }
      return null;
    },
    [graph, effectivePositions],
  );

  const handleBackgroundPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.button !== 0 && e.button !== 1) return;
    const target = e.target as Element;
    if (target.getAttribute('data-bg') === 'true' || target === svgRef.current) {
      onSelectNode(null);
      onSelectWire(null);
      svgRef.current?.setPointerCapture(e.pointerId);
      setPanState({
        startClient: { x: e.clientX, y: e.clientY },
        originPan: pan,
      });
    }
  };

  const handleNodePointerDown = (e: React.PointerEvent<SVGGElement>, node: GraphNode) => {
    e.stopPropagation();
    if (e.button !== 0) return;

    if (tool === 'poke') {
      if (node.kind === 'input') {
        onPokeInput(node.id);
      }
      onSelectNode(node.id);
      onSelectWire(null);
      return;
    }

    // Edit tool: select & begin drag-to-move snapping to dot grid
    onSelectNode(node.id);
    onSelectWire(null);
    const originPos = effectivePositions[node.id] ?? { x: 80, y: 60 };
    const startWorld = clientToWorld(e.clientX, e.clientY);
    svgRef.current?.setPointerCapture(e.pointerId);
    setDragNode({
      nodeId: node.id,
      startWorld,
      originPos,
      currentPos: originPos,
      moved: false,
    });
  };

  const handleOutputPortPointerDown = (
    e: React.PointerEvent<SVGCircleElement>,
    node: GraphNode,
  ) => {
    e.stopPropagation();
    if (e.button !== 0 || tool !== 'edit' || node.kind === 'loss') return;
    const pos = effectivePositions[node.id];
    if (!pos) return;
    const from = getOutputPortPosition(pos);
    const cursor = clientToWorld(e.clientX, e.clientY);
    svgRef.current?.setPointerCapture(e.pointerId);
    setConnectState({
      sourceId: node.id,
      from,
      cursor,
      hoverTargetId: null,
    });
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (connectState) {
      const cursor = clientToWorld(e.clientX, e.clientY);
      const hoverTargetId = findConnectTarget(cursor, connectState.sourceId);
      setConnectState({ ...connectState, cursor, hoverTargetId });
      return;
    }
    if (dragNode) {
      const now = clientToWorld(e.clientX, e.clientY);
      const rawX = dragNode.originPos.x + (now.x - dragNode.startWorld.x);
      const rawY = dragNode.originPos.y + (now.y - dragNode.startWorld.y);
      const snappedX = snapToGrid(rawX);
      const snappedY = snapToGrid(rawY);
      const moved =
        dragNode.moved ||
        snappedX !== dragNode.originPos.x ||
        snappedY !== dragNode.originPos.y;
      setDragNode({
        ...dragNode,
        currentPos: { x: snappedX, y: snappedY },
        moved,
      });
      return;
    }
    if (panState) {
      if (
        Math.abs(e.clientX - panState.startClient.x) > 2 ||
        Math.abs(e.clientY - panState.startClient.y) > 2
      ) {
        hasUserAdjustedViewRef.current = true;
      }
      setPan({
        x: panState.originPan.x + (e.clientX - panState.startClient.x),
        y: panState.originPan.y + (e.clientY - panState.startClient.y),
      });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (svgRef.current?.hasPointerCapture(e.pointerId)) {
      svgRef.current.releasePointerCapture(e.pointerId);
    }
    if (connectState) {
      if (connectState.hoverTargetId) {
        onConnectWire(connectState.sourceId, connectState.hoverTargetId);
      }
      setConnectState(null);
      return;
    }
    if (dragNode) {
      if (dragNode.moved) {
        onMoveNodeCommit(dragNode.nodeId, dragNode.currentPos);
      }
      setDragNode(null);
      return;
    }
    if (panState) {
      setPanState(null);
    }
  };

  const dotStep = GRID_SIZE * zoom;
  const dotRadius = Math.max(0.85, Math.min(1.5, 1.15 * zoom));

  const draftWirePath = useMemo(() => {
    if (!connectState) return '';
    const pts = routeOrthogonalWire(connectState.from, connectState.cursor);
    return pointsToSvgPath(pts);
  }, [connectState]);

  const svgClasses = [
    'schematic-svg',
    tool === 'poke' ? 'mode-poke' : 'mode-edit',
    panState ? 'is-panning' : '',
    connectState ? 'is-connecting' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <main className="center-pane" aria-label="Schematic canvas">
      <div ref={viewportRef} className="schematic-viewport">
        <svg
          ref={svgRef}
          id="schematic-svg"
          className={svgClasses}
          onPointerDown={handleBackgroundPointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onWheel={handleWheel}
        >
          <defs>
            <pattern
              id="algorisim-dot-grid"
              x={pan.x - dotStep / 2}
              y={pan.y - dotStep / 2}
              width={dotStep}
              height={dotStep}
              patternUnits="userSpaceOnUse"
            >
              <circle cx={dotStep / 2} cy={dotStep / 2} r={dotRadius} fill="var(--canvas-dot)" />
            </pattern>
          </defs>

          <rect width="100%" height="100%" fill="url(#algorisim-dot-grid)" data-bg="true" />

          <g transform={`translate(${pan.x} ${pan.y}) scale(${zoom})`}>
            {/* Layer 1: Orthogonal color-coded wires */}
            <g className="layer-wires">
              {wires.map((wire) => {
                const srcNode = nodeMap.get(wire.sourceId);
                const sigVal = srcNode ? srcNode.output.data[0] : 0;
                const isSelected = selectedWire?.id === wire.id;
                const isHovered = hoveredWireId === wire.id;
                const color =
                  wire.kind === 'loss-target'
                    ? 'var(--sig-zero)'
                    : getSignalColor(sigVal);
                const strokeWidth = getWireStrokeWidth(sigVal, isSelected || isHovered);

                const showWeightBadge = wire.kind === 'neuron' && wire.weight !== undefined;
                const showValueBadge = isSelected || isHovered;
                const weightText =
                  wire.weight !== undefined ? formatNumber(wire.weight, 2) : '';

                return (
                  <g
                    key={wire.id}
                    data-wire-id={wire.id}
                    onMouseEnter={() => setHoveredWireId(wire.id)}
                    onMouseLeave={() => setHoveredWireId((prev) => (prev === wire.id ? null : prev))}
                  >
                    {(isSelected || isHovered) && (
                      <path
                        d={wire.svgPath}
                        fill="none"
                        stroke="var(--accent-soft)"
                        strokeWidth={strokeWidth + 6}
                        strokeLinejoin="miter"
                      />
                    )}
                    <path
                      d={wire.svgPath}
                      fill="none"
                      stroke={isSelected ? 'var(--accent)' : color}
                      strokeWidth={strokeWidth}
                      strokeLinejoin="miter"
                      strokeDasharray={wire.kind === 'loss-target' ? '5 4' : undefined}
                      strokeLinecap="square"
                    />
                    {/* Wide invisible hit target for easy click selection */}
                    <path
                      d={wire.svgPath}
                      fill="none"
                      stroke="transparent"
                      strokeWidth={14}
                      className="schematic-wire-hit"
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        onSelectNode(null);
                        onSelectWire({
                          id: wire.id,
                          sourceId: wire.sourceId,
                          targetId: wire.targetId,
                          targetPortIndex: wire.targetPortIndex,
                        });
                      }}
                    />

                    {/* Crisp weight badge tucked near destination neuron pin */}
                    {showWeightBadge && (
                      <g
                        transform={`translate(${wire.to.x - 22}, ${
                          wire.totalTargetPorts > 1 &&
                          wire.targetPortIndex === wire.totalTargetPorts - 1
                            ? wire.to.y + 11
                            : wire.to.y - 10
                        })`}
                        pointerEvents="none"
                      >
                        <rect
                          x={-16}
                          y={-6.5}
                          width={32}
                          height={12.5}
                          rx={3}
                          fill="var(--wire-label-bg)"
                          stroke={isSelected ? 'var(--accent)' : 'var(--pill-border)'}
                          strokeWidth={0.85}
                        />
                        <text
                          textAnchor="middle"
                          y={2.5}
                          fontSize={8}
                          fontFamily="var(--font-mono)"
                          fontWeight={600}
                          fill={
                            (wire.weight ?? 0) > 0.01
                              ? 'var(--sig-pos)'
                              : (wire.weight ?? 0) < -0.01
                                ? 'var(--sig-neg)'
                                : 'var(--text-secondary)'
                          }
                        >
                          {weightText}
                        </text>
                      </g>
                    )}

                    {/* Signal value readout badge on hover or selection */}
                    {showValueBadge && (
                      <g
                        transform={`translate(${wire.labelPos.x}, ${wire.labelPos.y})`}
                        pointerEvents="none"
                      >
                        <rect
                          x={-22}
                          y={-8}
                          width={44}
                          height={16}
                          rx={4}
                          fill="var(--pill-bg)"
                          stroke="var(--accent)"
                          strokeWidth={1}
                        />
                        <text
                          textAnchor="middle"
                          y={3.5}
                          fontSize={9.5}
                          fontFamily="var(--font-mono)"
                          fontWeight={700}
                          fill="var(--text-primary)"
                        >
                          {formatNumber(sigVal, 2)}
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}

              {/* Live draft orthogonal wire when connecting ports in Edit mode */}
              {connectState && (
                <path
                  d={draftWirePath}
                  fill="none"
                  stroke="var(--accent)"
                  strokeWidth={2}
                  strokeDasharray="6 4"
                  pointerEvents="none"
                />
              )}
            </g>

            {/* Layer 2: Procedural Logisim-style schematic nodes */}
            <g className="layer-nodes">
              {graph?.nodes.map((node) => {
                const pos = effectivePositions[node.id] ?? { x: 80, y: 60 };
                const isSelected = selectedNodeId === node.id;
                const isActiveStep = activeStepNodeId === node.id;
                const isDropTarget = connectState?.hoverTargetId === node.id;
                const val = node.output.data[0];
                const hasNaN = Number.isNaN(val);
                const sigColor = getSignalColor(val);
                const totalInputs = getNodeInputCount(node);
                const strokeColor = hasNaN
                  ? 'var(--sig-nan)'
                  : isSelected || isDropTarget
                    ? 'var(--accent)'
                    : isActiveStep && activeStepPhase === 'backward'
                      ? 'var(--sig-grad)'
                      : isActiveStep
                        ? 'var(--accent)'
                        : 'var(--node-stroke)';

                const nodeClasses = [
                  'schematic-node',
                  tool === 'poke' && node.kind === 'input' ? 'poke-input' : '',
                  tool === 'edit' ? 'edit-node' : '',
                ]
                  .filter(Boolean)
                  .join(' ');

                return (
                  <g
                    key={node.id}
                    data-node-id={node.id}
                    data-node-kind={node.kind}
                    className={nodeClasses}
                    transform={`translate(${pos.x}, ${pos.y})`}
                    onPointerDown={(e) => handleNodePointerDown(e, node)}
                  >
                    {/* Selection / Active micro-step / Drop target halo */}
                    {(isSelected || isActiveStep || isDropTarget) && (
                      <rect
                        x={-4}
                        y={-4}
                        width={NODE_WIDTH + 8}
                        height={NODE_HEIGHT + 8}
                        rx={6}
                        fill="none"
                        stroke={
                          isActiveStep && activeStepPhase === 'backward'
                            ? 'var(--sig-grad)'
                            : 'var(--accent)'
                        }
                        strokeOpacity={isDropTarget ? 0.9 : 0.4}
                        strokeWidth={isDropTarget ? 2.5 : 3}
                      />
                    )}

                    {/* Node body */}
                    <rect
                      x={0}
                      y={0}
                      width={NODE_WIDTH}
                      height={NODE_HEIGHT}
                      rx={node.kind === 'loss' ? 10 : 4}
                      fill="var(--node-bg)"
                      stroke={strokeColor}
                      strokeWidth={isSelected || isActiveStep ? 2 : 1.35}
                    />

                    {/* Tinted header band */}
                    <rect
                      x={1}
                      y={1}
                      width={NODE_WIDTH - 2}
                      height={20}
                      rx={node.kind === 'loss' ? 9 : 3}
                      fill={getHeaderFill(node)}
                    />
                    <line
                      x1={1}
                      y1={21}
                      x2={NODE_WIDTH - 1}
                      y2={21}
                      stroke="var(--border)"
                      strokeWidth={0.9}
                    />

                    {/* Left Poke LED indicator for input pins */}
                    {node.kind === 'input' && (
                      <circle
                        cx={10}
                        cy={11}
                        r={4}
                        fill={sigColor}
                        stroke="var(--node-bg)"
                        strokeWidth={1}
                      />
                    )}

                    {/* Node ID label */}
                    <text
                      x={node.kind === 'input' ? 19 : 8}
                      y={14.5}
                      fontSize={11}
                      fontFamily="var(--font-mono)"
                      fontWeight={700}
                      fill="var(--text-primary)"
                    >
                      {node.id}
                    </text>

                    {/* Right header symbol (activation curve, op badge, lock icon) */}
                    {node.kind === 'neuron' && (
                      <g transform={`translate(${NODE_WIDTH - 24}, 5)`}>
                        <ActivationCurveGlyph kind={node.activation} />
                      </g>
                    )}
                    {node.kind === 'neuron' && node.frozen && (
                      <text
                        x={NODE_WIDTH - 34}
                        y={14}
                        fontSize={8.5}
                        fontFamily="var(--font-mono)"
                        fontWeight={700}
                        fill="var(--text-muted)"
                      >
                        FRZ
                      </text>
                    )}
                    {node.kind === 'op' && (
                      <text
                        x={NODE_WIDTH - 8}
                        y={14.5}
                        textAnchor="end"
                        fontSize={11}
                        fontFamily="var(--font-mono)"
                        fontWeight={700}
                        fill="var(--accent)"
                      >
                        {getOpGlyph(node.op)}
                      </text>
                    )}
                    {node.kind === 'loss' && (
                      <text
                        x={NODE_WIDTH - 9}
                        y={14}
                        textAnchor="end"
                        fontSize={9}
                        fontFamily="var(--font-mono)"
                        fontWeight={700}
                        fill="var(--sig-grad)"
                      >
                        {node.lossKind.toUpperCase()}
                      </text>
                    )}

                    {/* Lower body: crisp subtitle & live numeric readout */}
                    <text
                      x={8}
                      y={35}
                      fontSize={9.2}
                      fontFamily="var(--font-sans)"
                      fill="var(--text-muted)"
                    >
                      {getNodeSubtitle(node)}
                    </text>

                    <text
                      x={NODE_WIDTH - 8}
                      y={48}
                      textAnchor="end"
                      fontSize={12.5}
                      fontFamily="var(--font-mono)"
                      fontWeight={700}
                      fill={sigColor}
                    >
                      {formatTensorSummary(node.output, 3)}
                    </text>

                    {/* Tiny poke toggle badge inside input pin */}
                    {node.kind === 'input' && (
                      <text
                        x={8}
                        y={48}
                        fontSize={8.5}
                        fontFamily="var(--font-sans)"
                        fontWeight={600}
                        fill={tool === 'poke' ? 'var(--accent)' : 'var(--text-muted)'}
                      >
                        {tool === 'poke' ? 'CLICK' : 'PIN'}
                      </text>
                    )}

                    {/* Left-edge input ports */}
                    {Array.from({ length: totalInputs }).map((_, portIdx) => {
                      const localPt = getInputPortPosition({ x: 0, y: 0 }, portIdx, totalInputs);
                      return (
                        <circle
                          key={portIdx}
                          cx={localPt.x}
                          cy={localPt.y}
                          r={PORT_RADIUS}
                          fill="var(--port-fill)"
                          stroke={isDropTarget ? 'var(--accent)' : 'var(--port-stroke)'}
                          strokeWidth={1.4}
                        />
                      );
                    })}

                    {/* Right-edge output port (draggable in Edit mode to connect wires) */}
                    {node.kind !== 'loss' && (
                      <g>
                        <circle
                          cx={NODE_WIDTH}
                          cy={NODE_HEIGHT / 2}
                          r={PORT_RADIUS}
                          fill={sigColor}
                          stroke="var(--node-bg)"
                          strokeWidth={1.3}
                          pointerEvents="none"
                        />
                        {tool === 'edit' && (
                          <circle
                            data-port-out={node.id}
                            cx={NODE_WIDTH}
                            cy={NODE_HEIGHT / 2}
                            r={10}
                            fill="transparent"
                            className="schematic-port-out"
                            onPointerDown={(e) => handleOutputPortPointerDown(e, node)}
                          >
                            <title>Drag from {node.id} output pin to connect wire</title>
                          </circle>
                        )}
                      </g>
                    )}
                  </g>
                );
              })}
            </g>
          </g>
        </svg>
      </div>

      {/* Docked Center Pane Footer (no floating overlapping windows) */}
      <footer className="canvas-footer">
        <div className="canvas-footer-left">
          {statusMessage ? (
            <span className={`canvas-status-msg${statusMessage.tone === 'info' ? ' info' : ''}`}>
              {statusMessage.text}
            </span>
          ) : (
            <span className="canvas-hint">
              {tool === 'poke'
                ? 'Poke mode: click input pins to toggle values · Drag canvas to pan'
                : 'Edit mode: drag nodes to snap · Drag output pin to wire · Delete removes selection'}
            </span>
          )}
        </div>
        <div className="canvas-footer-right">
          <span className="legend-swatch">
            <span className="swatch-dot" style={{ background: 'var(--sig-pos)' }} />+
          </span>
          <span className="legend-swatch">
            <span className="swatch-dot" style={{ background: 'var(--sig-zero)' }} />0
          </span>
          <span className="legend-swatch">
            <span className="swatch-dot" style={{ background: 'var(--sig-neg)' }} />−
          </span>
          <div className="zoom-controls">
            <button
              id="zoom-out-btn"
              type="button"
              className="mini-btn"
              onClick={() => handleZoomBy(0.85)}
              title="Zoom out"
              aria-label="Zoom out"
            >
              −
            </button>
            <span id="zoom-readout" className="zoom-readout">
              {Math.round(zoom * 100)}%
            </span>
            <button
              id="zoom-in-btn"
              type="button"
              className="mini-btn"
              onClick={() => handleZoomBy(1.18)}
              title="Zoom in"
              aria-label="Zoom in"
            >
              +
            </button>
            <button
              id="zoom-fit-btn"
              type="button"
              className="mini-btn"
              onClick={() => fitView(true)}
              title="Fit schematic to view"
            >
              Fit
            </button>
          </div>
        </div>
      </footer>
    </main>
  );
}
