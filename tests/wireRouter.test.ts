import { describe, expect, it } from 'vitest';
import { applyLayout } from '../src/algo/layout';
import { parseAlgo } from '../src/algo/parser';
import {
  GRID_SIZE,
  NODE_HEIGHT,
  NODE_WIDTH,
  buildGraphWires,
  getInputPortPosition,
  getOutputPortPosition,
  getWireMidpoint,
  isStrictlyOrthogonal,
  pointsToSvgPath,
  routeOrthogonalWire,
  snapToGrid,
} from '../src/ui/canvas/wireRouter';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

describe('wireRouter geometry', () => {
  it('snaps coordinates cleanly to the dot grid', () => {
    expect(GRID_SIZE).toBe(20);
    expect(snapToGrid(0)).toBe(0);
    expect(snapToGrid(9)).toBe(0);
    expect(snapToGrid(11)).toBe(20);
    expect(snapToGrid(149)).toBe(140);
    expect(snapToGrid(-12)).toBe(-20);
  });

  it('computes output and evenly distributed input ports on node edges', () => {
    const pos = { x: 80, y: 60 };
    expect(getOutputPortPosition(pos)).toEqual({
      x: 80 + NODE_WIDTH,
      y: 60 + NODE_HEIGHT / 2,
    });
    expect(getInputPortPosition(pos, 0, 1)).toEqual({
      x: 80,
      y: 60 + NODE_HEIGHT / 2,
    });
    const p0 = getInputPortPosition(pos, 0, 2);
    const p1 = getInputPortPosition(pos, 1, 2);
    expect(p0.x).toBe(80);
    expect(p1.x).toBe(80);
    expect(p0.y).toBeLessThan(p1.y);
    expect(p0.y).toBeGreaterThan(60);
    expect(p1.y).toBeLessThan(60 + NODE_HEIGHT);
  });

  it('routes straight, forward-bent, and backward loopback wires strictly orthogonally', () => {
    const straight = routeOrthogonalWire({ x: 200, y: 100 }, { x: 340, y: 100 });
    expect(straight).toHaveLength(2);
    expect(isStrictlyOrthogonal(straight)).toBe(true);

    const forward = routeOrthogonalWire({ x: 200, y: 80 }, { x: 320, y: 180 });
    expect(forward.length).toBeGreaterThanOrEqual(4);
    expect(isStrictlyOrthogonal(forward)).toBe(true);
    expect(pointsToSvgPath(forward)).toMatch(/^M /);

    const loopback = routeOrthogonalWire({ x: 400, y: 100 }, { x: 200, y: 160 });
    expect(loopback.length).toBeGreaterThanOrEqual(5);
    expect(isStrictlyOrthogonal(loopback)).toBe(true);
  });

  it('separates parallel wire vertical channels', () => {
    const from = { x: 200, y: 80 };
    const to = { x: 340, y: 180 };
    const w0 = routeOrthogonalWire(from, to, { channelIndex: 0, channelCount: 3, laneStep: 12 });
    const w1 = routeOrthogonalWire(from, to, { channelIndex: 1, channelCount: 3, laneStep: 12 });
    const w2 = routeOrthogonalWire(from, to, { channelIndex: 2, channelCount: 3, laneStep: 12 });

    expect(w0[1].x).toBeLessThan(w1[1].x);
    expect(w1[1].x).toBeLessThan(w2[1].x);
  });

  it('routes all wires in both .algo presets with strict orthogonality', () => {
    for (const file of ['01_linear_regression.algo', '02_xor_mlp.algo']) {
      const src = readFileSync(join(process.cwd(), 'presets', file), 'utf8');
      const parsed = parseAlgo(src);
      expect(parsed.ok).toBe(true);
      if (!parsed.ok) continue;
      applyLayout(parsed.doc.graph);
      const positions = Object.fromEntries(
        parsed.doc.graph.nodes.map((n) => [n.id, n.pos!]),
      );
      const wires = buildGraphWires(parsed.doc.graph, positions);
      expect(wires.length).toBeGreaterThan(0);
      for (const w of wires) {
        expect(isStrictlyOrthogonal(w.points), `wire ${w.id} not orthogonal`).toBe(true);
        const mid = getWireMidpoint(w.points);
        expect(Number.isFinite(mid.x) && Number.isFinite(mid.y)).toBe(true);
      }
    }
  });
});
