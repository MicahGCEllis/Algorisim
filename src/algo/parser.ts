import {
  type ComputeGraph,
  type GraphNode,
  type LossNode,
  type NeuronInput,
  type NeuronNode,
  type NodePosition,
  type OpNode,
  topologicalSort,
} from '../engine/graph';
import {
  type ActivationKind,
  type AtomicOpKind,
  type LossKind,
  type OptimizerKind,
  isActivationKind,
} from '../engine/ops';
import { type OptimizerConfig } from '../engine/optimizer';
import {
  type Shape,
  createSeededRng,
  createTensor,
  numel,
  scalar,
  shapeEquals,
  zeros,
} from '../engine/tensor';

export type AlgoViewType =
  | 'regression_1d'
  | '2d_classifier'
  | 'cluster_2d'
  | 'grid_8x8'
  | 'text_agent'
  | 'rl_maze'
  | 'scalar_trace';

export const ALGO_VIEW_TYPES: readonly AlgoViewType[] = [
  'regression_1d',
  '2d_classifier',
  'cluster_2d',
  'grid_8x8',
  'text_agent',
  'rl_maze',
  'scalar_trace',
];

const VIEW_TYPE_SET = new Set<string>(ALGO_VIEW_TYPES);
const ACTIVATION_SET = new Set<string>(['linear', 'relu', 'sigmoid', 'tanh', 'gelu']);
const LOSS_SET = new Set<string>(['mse', 'bce', 'ce']);
const OPTIMIZER_SET = new Set<string>(['sgd', 'momentum', 'adam', 'none']);
const IMPLEMENTED_OP_SET = new Set<string>([
  'add',
  'sub',
  'mul',
  'div',
  'matmul',
  'relu',
  'sigmoid',
  'tanh',
  'gelu',
  'square',
  'sqrt',
  'sum',
  'mean',
  'linear',
]);
const PLANNED_OP_SET = new Set<string>([
  'max',
  'softmax',
  'dist_l2',
  'cosine',
  'compare_lt',
  'argmax',
  'topk',
  'gather',
  'window_3x3',
  'mux',
  'noise',
  'quantize',
]);

const IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const FLOAT_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const INT_RE = /^\d+$/;

export interface AlgoParseError {
  line: number; // 1-indexed
  column: number; // 1-indexed
  message: string;
}

export type AlgoLineMeta =
  | { kind: 'blank'; raw: string }
  | { kind: 'comment'; raw: string }
  | { kind: 'view'; raw: string; view: AlgoViewType }
  | { kind: 'dataset'; raw: string; dataset: string }
  | {
      kind: 'in';
      raw: string;
      ids: string[];
      shape?: number[];
      hadPos: boolean;
    }
  | { kind: 'node'; raw: string; id: string; hadPos: boolean }
  | {
      kind: 'param';
      raw: string;
      id: string;
      shape: number[];
      hadPos: boolean;
    }
  | { kind: 'const'; raw: string; id: string; hadPos: boolean }
  | { kind: 'op'; raw: string; id: string; hadPos: boolean }
  | {
      kind: 'loss';
      raw: string;
      lossId: string;
      lossKind: LossKind;
      predId: string;
      targetLabel: string;
      hadPos: boolean;
    }
  | { kind: 'opt'; raw: string }
  | { kind: 'query'; raw: string; inputs: string[]; outputs: string[] };

export interface AlgoDocument {
  view: AlgoViewType;
  dataset?: string;
  graph: ComputeGraph;
  optimizer: OptimizerConfig;
  query?: { inputs: string[]; outputs: string[] };
  lines: AlgoLineMeta[];
}

export interface ParseAlgoOptions {
  seed?: number;
}

export type ParseAlgoResult =
  | { ok: true; doc: AlgoDocument }
  | { ok: false; errors: AlgoParseError[] };

interface ParsedInputEntry {
  kind: 'input';
  id: string;
  shape: number[];
  pos?: NodePosition;
  line: number;
  column: number;
}

interface ParsedConstEntry {
  kind: 'const';
  id: string;
  value: number;
  pos?: NodePosition;
  line: number;
  column: number;
}

interface ParsedParamEntry {
  kind: 'param';
  id: string;
  shape: number[];
  values: number[];
  frozen?: boolean;
  pos?: NodePosition;
  line: number;
  column: number;
}

interface ParsedNeuronEntry {
  kind: 'neuron';
  id: string;
  activation: ActivationKind;
  connections: Array<{ sourceId: string; weight: number; col: number }>;
  bias: number;
  frozen?: boolean;
  pos?: NodePosition;
  line: number;
  column: number;
}

interface ParsedOpEntry {
  kind: 'op';
  id: string;
  op: AtomicOpKind;
  inputIds: Array<{ id: string; col: number }>;
  pos?: NodePosition;
  line: number;
  column: number;
}

interface ParsedLossEntry {
  kind: 'loss';
  lossId: string;
  lossKind: LossKind;
  predId: string;
  predCol: number;
  targetLabel: string;
  targetCol: number;
  pos?: NodePosition;
  line: number;
  column: number;
}

interface ParsedQueryEntry {
  inputs: Array<{ id: string; col: number }>;
  outputs: Array<{ id: string; col: number }>;
  line: number;
}

type NodeEntry =
  | ParsedInputEntry
  | ParsedConstEntry
  | ParsedParamEntry
  | ParsedNeuronEntry
  | ParsedOpEntry;

function parseFiniteFloat(token: string): number | null {
  if (!FLOAT_RE.test(token)) return null;
  const value = Number(token);
  if (!Number.isFinite(value)) return null;
  return value;
}

function stripPositionSuffix(
  text: string,
  lineNum: number,
  baseCol: number,
  errors: AlgoParseError[],
): { body: string; pos?: NodePosition; hadPos: boolean } {
  const idx = text.lastIndexOf('@(');
  if (idx === -1) {
    return { body: text, hadPos: false };
  }
  const suffix = text.slice(idx);
  const body = text.slice(0, idx).trimEnd();
  if (!suffix.endsWith(')')) {
    errors.push({
      line: lineNum,
      column: baseCol + idx,
      message: "Malformed position suffix; expected '@(x,y)'",
    });
    return { body, hadPos: true };
  }
  const inner = suffix.slice(2, -1);
  const parts = inner.split(',');
  if (parts.length !== 2) {
    errors.push({
      line: lineNum,
      column: baseCol + idx,
      message: "Position suffix '@(x,y)' must contain exactly two numbers",
    });
    return { body, hadPos: true };
  }
  const xStr = parts[0].trim();
  const yStr = parts[1].trim();
  const x = parseFiniteFloat(xStr);
  const y = parseFiniteFloat(yStr);
  if (x === null || y === null) {
    errors.push({
      line: lineNum,
      column: baseCol + idx + 2,
      message: `Invalid position coordinates '${inner}'; expected finite numbers`,
    });
    return { body, hadPos: true };
  }
  return { body, pos: { x, y }, hadPos: true };
}

function parseShapeBracket(
  rawInner: string,
  lineNum: number,
  col: number,
  allowEmpty: boolean,
  errors: AlgoParseError[],
): number[] | null {
  const trimmed = rawInner.trim();
  if (trimmed === '') {
    if (allowEmpty) return [];
    errors.push({ line: lineNum, column: col, message: 'Empty shape brackets []' });
    return null;
  }
  const parts = trimmed.split(',');
  const dims: number[] = [];
  for (const part of parts) {
    const dimStr = part.trim();
    if (!INT_RE.test(dimStr)) {
      errors.push({
        line: lineNum,
        column: col,
        message: `Invalid shape dimension '${dimStr}'; expected positive integer`,
      });
      return null;
    }
    const dim = Number(dimStr);
    if (!Number.isSafeInteger(dim) || dim <= 0) {
      errors.push({
        line: lineNum,
        column: col,
        message: `Shape dimension '${dimStr}' must be a positive integer`,
      });
      return null;
    }
    dims.push(dim);
  }
  return dims;
}

function inferOpOutputShape(
  op: AtomicOpKind,
  inputShapes: readonly Shape[],
  entry: ParsedOpEntry,
): { shape: number[] } | { error: AlgoParseError } {
  if (isActivationKind(op) || op === 'square' || op === 'sqrt') {
    if (inputShapes.length !== 1) {
      return {
        error: {
          line: entry.line,
          column: entry.column,
          message: `Op '${op}' expects 1 argument, got ${inputShapes.length}`,
        },
      };
    }
    return { shape: [...inputShapes[0]] };
  }
  if (op === 'sum' || op === 'mean') {
    if (inputShapes.length !== 1) {
      return {
        error: {
          line: entry.line,
          column: entry.column,
          message: `Op '${op}' expects 1 argument, got ${inputShapes.length}`,
        },
      };
    }
    return { shape: [] };
  }
  if (op === 'add' || op === 'sub' || op === 'mul' || op === 'div') {
    if (inputShapes.length !== 2) {
      return {
        error: {
          line: entry.line,
          column: entry.column,
          message: `Op '${op}' expects 2 arguments, got ${inputShapes.length}`,
        },
      };
    }
    if (!shapeEquals(inputShapes[0], inputShapes[1])) {
      return {
        error: {
          line: entry.line,
          column: entry.column,
          message: `Op '${op}' shape mismatch: [${inputShapes[0].join(', ')}] vs [${inputShapes[1].join(', ')}]`,
        },
      };
    }
    return { shape: [...inputShapes[0]] };
  }
  // matmul
  if (inputShapes.length !== 2) {
    return {
      error: {
        line: entry.line,
        column: entry.column,
        message: `Op 'matmul' expects 2 arguments, got ${inputShapes.length}`,
      },
    };
  }
  const a = inputShapes[0];
  const b = inputShapes[1];
  if (a.length !== 2 || b.length !== 2) {
    return {
      error: {
        line: entry.line,
        column: entry.column,
        message: `Op 'matmul' expects 2D matrices, got [${a.join(', ')}] and [${b.join(', ')}]`,
      },
    };
  }
  if (a[1] !== b[0]) {
    return {
      error: {
        line: entry.line,
        column: entry.column,
        message: `Op 'matmul' inner dimensions must match: [${a.join(', ')}] @ [${b.join(', ')}]`,
      },
    };
  }
  return { shape: [a[0], b[1]] };
}

function splitFirstWord(trimmed: string): [string, string, number] {
  const match = /^(\S+)(?:\s+([\s\S]*))?$/.exec(trimmed);
  if (!match) return ['', '', 0];
  const keyword = match[1];
  const rest = match[2] ?? '';
  const restOffset = match[2] !== undefined ? trimmed.indexOf(rest, keyword.length) : trimmed.length;
  return [keyword, rest, restOffset];
}

export function parseAlgo(source: string, options?: ParseAlgoOptions): ParseAlgoResult {
  const errors: AlgoParseError[] = [];
  const rng = createSeededRng(options?.seed ?? 42);
  const rawLines = source.split(/\r?\n/);

  // Drop a single trailing empty line produced by POSIX trailing newline so line meta stays clean.
  if (rawLines.length > 0 && rawLines[rawLines.length - 1] === '') {
    rawLines.pop();
  }

  let view: AlgoViewType | undefined;
  let dataset: string | undefined;
  let optimizer: OptimizerConfig | undefined;
  let lossEntry: ParsedLossEntry | undefined;
  let queryEntry: ParsedQueryEntry | undefined;

  const linesMeta: AlgoLineMeta[] = [];
  const nodeEntries: NodeEntry[] = [];
  const declaredNodes = new Map<string, { line: number; column: number; kind: NodeEntry['kind'] | 'loss' }>();

  const registerId = (
    id: string,
    kind: NodeEntry['kind'] | 'loss',
    line: number,
    column: number,
  ): boolean => {
    const existing = declaredNodes.get(id);
    if (existing) {
      errors.push({
        line,
        column,
        message: `Duplicate identifier '${id}' (already declared on line ${existing.line})`,
      });
      return false;
    }
    declaredNodes.set(id, { line, column, kind });
    return true;
  };

  for (let i = 0; i < rawLines.length; i++) {
    const raw = rawLines[i];
    const lineNum = i + 1;
    const leadingWs = raw.length - raw.trimStart().length;
    const trimmed = raw.trim();
    const baseCol = leadingWs + 1;

    if (trimmed === '') {
      linesMeta.push({ kind: 'blank', raw });
      continue;
    }
    if (trimmed.startsWith('#')) {
      linesMeta.push({ kind: 'comment', raw });
      continue;
    }

    const [keyword, rest, restOffset] = splitFirstWord(trimmed);
    const restCol = baseCol + restOffset;

    switch (keyword) {
      case 'view': {
        if (view !== undefined) {
          errors.push({
            line: lineNum,
            column: baseCol,
            message: "Duplicate 'view' directive; only 1 is allowed per file",
          });
          continue;
        }
        if (rest === '') {
          errors.push({
            line: lineNum,
            column: baseCol + keyword.length,
            message: `Missing view type; expected one of: ${ALGO_VIEW_TYPES.join(', ')}`,
          });
          continue;
        }
        if (/\s/.test(rest)) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: `Unexpected extra tokens in 'view' directive: '${rest}'`,
          });
          continue;
        }
        if (!VIEW_TYPE_SET.has(rest)) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: `Unknown view type '${rest}'; expected one of: ${ALGO_VIEW_TYPES.join(', ')}`,
          });
          continue;
        }
        view = rest as AlgoViewType;
        linesMeta.push({ kind: 'view', raw, view });
        break;
      }

      case 'dataset': {
        if (dataset !== undefined) {
          errors.push({
            line: lineNum,
            column: baseCol,
            message: "Duplicate 'dataset' directive; only 1 is allowed per file",
          });
          continue;
        }
        if (rest === '' || !IDENT_RE.test(rest)) {
          errors.push({
            line: lineNum,
            column: rest === '' ? baseCol + keyword.length : restCol,
            message: `Invalid dataset name '${rest}'; expected identifier`,
          });
          continue;
        }
        dataset = rest;
        linesMeta.push({ kind: 'dataset', raw, dataset });
        break;
      }

      case 'in': {
        if (rest === '') {
          errors.push({
            line: lineNum,
            column: baseCol + keyword.length,
            message: "Expected input name(s) after 'in'",
          });
          continue;
        }
        const { body, pos, hadPos } = stripPositionSuffix(rest, lineNum, restCol, errors);
        if (body === '') {
          errors.push({
            line: lineNum,
            column: restCol,
            message: "Expected input name(s) before position suffix",
          });
          continue;
        }
        const shapedMatch = /^([A-Za-z_][A-Za-z0-9_]*)\s*\[([^\]]*)\]$/.exec(body);
        if (shapedMatch) {
          const id = shapedMatch[1];
          const shapeCol = restCol + body.indexOf('[') + 1;
          const shape = parseShapeBracket(shapedMatch[2], lineNum, shapeCol, true, errors);
          if (!shape) continue;
          if (registerId(id, 'input', lineNum, restCol)) {
            nodeEntries.push({
              kind: 'input',
              id,
              shape,
              pos,
              line: lineNum,
              column: restCol,
            });
          }
          linesMeta.push({ kind: 'in', raw, ids: [id], shape, hadPos });
          break;
        }

        const parts = body.split(',');
        const ids: string[] = [];
        let searchFrom = 0;
        let valid = true;
        for (const part of parts) {
          const name = part.trim();
          const partIdx = body.indexOf(part, searchFrom);
          const nameCol = restCol + partIdx + (part.length - part.trimStart().length);
          searchFrom = partIdx + part.length;
          if (name === '' || !IDENT_RE.test(name)) {
            errors.push({
              line: lineNum,
              column: nameCol,
              message: `Invalid input identifier '${name}'`,
            });
            valid = false;
            continue;
          }
          ids.push(name);
        }
        if (!valid || ids.length === 0) continue;

        if (hadPos && ids.length > 1) {
          errors.push({
            line: lineNum,
            column: restCol + rest.lastIndexOf('@('),
            message: "Cannot apply a single '@(x,y)' position to multiple inputs; declare each positioned input on its own 'in' line",
          });
          continue;
        }

        for (let idx = 0; idx < ids.length; idx++) {
          const id = ids[idx];
          const idCol = restCol + body.indexOf(id);
          if (registerId(id, 'input', lineNum, idCol)) {
            nodeEntries.push({
              kind: 'input',
              id,
              shape: [],
              pos: ids.length === 1 ? pos : undefined,
              line: lineNum,
              column: idCol,
            });
          }
        }
        linesMeta.push({ kind: 'in', raw, ids, hadPos });
        break;
      }

      case 'node': {
        if (rest === '') {
          errors.push({
            line: lineNum,
            column: baseCol + keyword.length,
            message: "Expected neuron definition after 'node'",
          });
          continue;
        }
        const { body, pos, hadPos } = stripPositionSuffix(rest, lineNum, restCol, errors);
        const sections = body.split('|');
        if (sections.length !== 3) {
          errors.push({
            line: lineNum,
            column: restCol,
            message:
              "Expected 'node <id> = <act> | <src>[<w>] ... | bias <b> [frozen]' (exactly 2 '|' separators)",
          });
          continue;
        }

        const header = sections[0].trim();
        const connStr = sections[1].trim();
        const biasStr = sections[2].trim();
        const connBaseCol = restCol + sections[0].length + 1 + (sections[1].length - sections[1].trimStart().length);
        const biasBaseCol =
          restCol + sections[0].length + 1 + sections[1].length + 1 + (sections[2].length - sections[2].trimStart().length);

        const eqIdx = header.indexOf('=');
        if (eqIdx === -1) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: "Missing '=' in node declaration",
          });
          continue;
        }
        const id = header.slice(0, eqIdx).trim();
        const act = header.slice(eqIdx + 1).trim();
        const actCol = restCol + header.indexOf(act, eqIdx + 1);

        if (!IDENT_RE.test(id)) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: `Invalid node identifier '${id}'`,
          });
          continue;
        }
        if (!ACTIVATION_SET.has(act)) {
          errors.push({
            line: lineNum,
            column: actCol,
            message: `Unknown activation '${act}'; expected one of: linear, relu, sigmoid, tanh, gelu`,
          });
          continue;
        }

        if (connStr === '') {
          errors.push({
            line: lineNum,
            column: connBaseCol,
            message: `Neuron '${id}' must have at least one input connection`,
          });
          continue;
        }

        const connTokens = connStr.split(/\s+/);
        const connections: Array<{ sourceId: string; weight: number; col: number }> = [];
        let connSearch = 0;
        let connValid = true;
        for (const tok of connTokens) {
          const tokOffset = connStr.indexOf(tok, connSearch);
          const tokCol = connBaseCol + tokOffset;
          connSearch = tokOffset + tok.length;

          const match = /^([A-Za-z_][A-Za-z0-9_]*)\[([^\]]*)\]$/.exec(tok);
          if (!match) {
            errors.push({
              line: lineNum,
              column: tokCol,
              message: `Invalid connection '${tok}'; expected '<src>[<weight>]'`,
            });
            connValid = false;
            continue;
          }
          const srcId = match[1];
          const wToken = match[2].trim();
          const wCol = tokCol + srcId.length + 1;
          let weight: number;
          if (wToken === 'rand') {
            weight = (rng() * 2 - 1) * 0.8;
          } else {
            const parsed = parseFiniteFloat(wToken);
            if (parsed === null) {
              errors.push({
                line: lineNum,
                column: wCol,
                message: `Invalid weight '${wToken}'; expected finite float or 'rand'`,
              });
              connValid = false;
              continue;
            }
            weight = parsed;
          }
          connections.push({ sourceId: srcId, weight, col: tokCol });
        }

        const biasTokens = biasStr.split(/\s+/).filter(Boolean);
        if (biasTokens.length < 2 || biasTokens.length > 3 || biasTokens[0] !== 'bias') {
          errors.push({
            line: lineNum,
            column: biasBaseCol,
            message: "Expected 'bias <float|rand> [frozen]'",
          });
          continue;
        }
        const bToken = biasTokens[1];
        const bCol = biasBaseCol + biasStr.indexOf(bToken, 4);
        let bias: number;
        if (bToken === 'rand') {
          bias = (rng() * 2 - 1) * 0.8;
        } else {
          const parsedBias = parseFiniteFloat(bToken);
          if (parsedBias === null) {
            errors.push({
              line: lineNum,
              column: bCol,
              message: `Invalid bias '${bToken}'; expected finite float or 'rand'`,
            });
            continue;
          }
          bias = parsedBias;
        }
        let frozen = false;
        if (biasTokens.length === 3) {
          if (biasTokens[2] !== 'frozen') {
            errors.push({
              line: lineNum,
              column: biasBaseCol + biasStr.lastIndexOf(biasTokens[2]),
              message: `Unexpected trailing token '${biasTokens[2]}'; expected 'frozen'`,
            });
            continue;
          }
          frozen = true;
        }

        if (!connValid) continue;
        if (registerId(id, 'neuron', lineNum, restCol)) {
          nodeEntries.push({
            kind: 'neuron',
            id,
            activation: act as ActivationKind,
            connections,
            bias,
            frozen: frozen || undefined,
            pos,
            line: lineNum,
            column: restCol,
          });
        }
        linesMeta.push({ kind: 'node', raw, id, hadPos });
        break;
      }

      case 'const': {
        if (rest === '') {
          errors.push({
            line: lineNum,
            column: baseCol + keyword.length,
            message: "Expected 'const <id> = <number>'",
          });
          continue;
        }
        const { body, pos, hadPos } = stripPositionSuffix(rest, lineNum, restCol, errors);
        const eqIdx = body.indexOf('=');
        if (eqIdx === -1) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: "Missing '=' in const declaration",
          });
          continue;
        }
        const id = body.slice(0, eqIdx).trim();
        const valStr = body.slice(eqIdx + 1).trim();
        if (!IDENT_RE.test(id)) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: `Invalid const identifier '${id}'`,
          });
          continue;
        }
        const value = parseFiniteFloat(valStr);
        if (value === null) {
          errors.push({
            line: lineNum,
            column: restCol + body.indexOf(valStr, eqIdx + 1),
            message: `Invalid const value '${valStr}'; expected finite number`,
          });
          continue;
        }
        if (registerId(id, 'const', lineNum, restCol)) {
          nodeEntries.push({ kind: 'const', id, value, pos, line: lineNum, column: restCol });
        }
        linesMeta.push({ kind: 'const', raw, id, hadPos });
        break;
      }

      case 'param': {
        if (rest === '') {
          errors.push({
            line: lineNum,
            column: baseCol + keyword.length,
            message: "Expected 'param <id> [<shape>] = [<f0>, ...]'",
          });
          continue;
        }
        const { body, pos, hadPos } = stripPositionSuffix(rest, lineNum, restCol, errors);
        const match = /^([A-Za-z_][A-Za-z0-9_]*)\s*\[([^\]]*)\]\s*=\s*([\s\S]+)$/.exec(body);
        if (!match) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: "Expected 'param <id> [<shape>] = [<f0>, ...]' or '= rand(seed=<int>)'",
          });
          continue;
        }
        const id = match[1];
        const shapeCol = restCol + body.indexOf('[') + 1;
        const shape = parseShapeBracket(match[2], lineNum, shapeCol, true, errors);
        if (!shape) continue;

        let rhs = match[3].trim();
        let frozen = false;
        const frozenMatch = /^([\s\S]+?)\s+frozen$/.exec(rhs);
        if (frozenMatch) {
          rhs = frozenMatch[1].trim();
          frozen = true;
        }

        const expectedSize = numel(shape);
        const rhsCol = restCol + body.indexOf(rhs, body.indexOf('='));
        let values: number[] = [];

        const randMatch = /^rand\(\s*(?:seed\s*=\s*(\d+))?\s*\)$/.exec(rhs);
        if (randMatch) {
          const seed = randMatch[1] !== undefined ? Number(randMatch[1]) : options?.seed ?? 42;
          const paramRng = createSeededRng(seed);
          values = Array.from({ length: expectedSize }, () => (paramRng() * 2 - 1) * 0.8);
        } else if (rhs.startsWith('[') && rhs.endsWith(']')) {
          const inner = rhs.slice(1, -1).trim();
          if (inner === '') {
            values = [];
          } else {
            const parts = inner.split(',');
            let validVals = true;
            for (const part of parts) {
              const numStr = part.trim();
              const num = parseFiniteFloat(numStr);
              if (num === null) {
                errors.push({
                  line: lineNum,
                  column: rhsCol,
                  message: `Invalid param value '${numStr}'; expected finite float`,
                });
                validVals = false;
                continue;
              }
              values.push(num);
            }
            if (!validVals) continue;
          }
          if (values.length !== expectedSize) {
            errors.push({
              line: lineNum,
              column: rhsCol,
              message: `Param '${id}' shape [${shape.join(', ')}] expects ${expectedSize} value(s), got ${values.length}`,
            });
            continue;
          }
        } else {
          errors.push({
            line: lineNum,
            column: rhsCol,
            message: `Invalid param initializer '${rhs}'; expected '[<f0>, ...]' or 'rand(seed=<int>)'`,
          });
          continue;
        }

        if (registerId(id, 'param', lineNum, restCol)) {
          nodeEntries.push({
            kind: 'param',
            id,
            shape,
            values,
            frozen: frozen || undefined,
            pos,
            line: lineNum,
            column: restCol,
          });
        }
        linesMeta.push({ kind: 'param', raw, id, shape, hadPos });
        break;
      }

      case 'memory': {
        errors.push({
          line: lineNum,
          column: baseCol,
          message: "'memory' nodes are not supported by the current engine yet (planned for M7)",
        });
        break;
      }

      case 'op': {
        if (rest === '') {
          errors.push({
            line: lineNum,
            column: baseCol + keyword.length,
            message: "Expected 'op <id> = <op_kind>(<arg1>, ...)'",
          });
          continue;
        }
        const { body, pos, hadPos } = stripPositionSuffix(rest, lineNum, restCol, errors);
        const match = /^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)$/.exec(
          body,
        );
        if (!match) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: "Expected 'op <id> = <op_kind>(<arg1>, ...)'",
          });
          continue;
        }
        const id = match[1];
        const opName = match[2];
        const opCol = restCol + body.indexOf(opName, body.indexOf('='));
        if (PLANNED_OP_SET.has(opName)) {
          errors.push({
            line: lineNum,
            column: opCol,
            message: `Op '${opName}' is not supported by the current engine yet (planned for M7/M8)`,
          });
          continue;
        }
        if (!IMPLEMENTED_OP_SET.has(opName)) {
          errors.push({
            line: lineNum,
            column: opCol,
            message: `Unknown op '${opName}'`,
          });
          continue;
        }
        const argsRaw = match[3].trim();
        const argsBaseCol = restCol + body.indexOf('(') + 1;
        const inputIds: Array<{ id: string; col: number }> = [];
        let validArgs = true;
        if (argsRaw !== '') {
          const argParts = match[3].split(',');
          let searchFrom = 0;
          for (const part of argParts) {
            const arg = part.trim();
            const partOffset = match[3].indexOf(part, searchFrom);
            const argCol = argsBaseCol + partOffset + (part.length - part.trimStart().length);
            searchFrom = partOffset + part.length;
            if (!IDENT_RE.test(arg)) {
              errors.push({
                line: lineNum,
                column: argCol,
                message: `Invalid op argument '${arg}'; expected node identifier`,
              });
              validArgs = false;
              continue;
            }
            inputIds.push({ id: arg, col: argCol });
          }
        }
        if (!validArgs) continue;

        if (registerId(id, 'op', lineNum, restCol)) {
          nodeEntries.push({
            kind: 'op',
            id,
            op: opName as AtomicOpKind,
            inputIds,
            pos,
            line: lineNum,
            column: restCol,
          });
        }
        linesMeta.push({ kind: 'op', raw, id, hadPos });
        break;
      }

      case 'loss': {
        if (lossEntry !== undefined) {
          errors.push({
            line: lineNum,
            column: baseCol,
            message: "Duplicate 'loss' directive; only 1 is allowed per file",
          });
          continue;
        }
        if (rest === '') {
          errors.push({
            line: lineNum,
            column: baseCol + keyword.length,
            message: "Expected 'loss <mse|bce|ce>(<pred_id>, target)'",
          });
          continue;
        }
        const { body, pos, hadPos } = stripPositionSuffix(rest, lineNum, restCol, errors);
        const match = /^([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)$/.exec(body);
        if (!match) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: "Expected 'loss <mse|bce|ce>(<pred_id>, target)'",
          });
          continue;
        }
        const lossName = match[1];
        if (!LOSS_SET.has(lossName)) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: `Unknown loss '${lossName}'; expected one of: mse, bce, ce`,
          });
          continue;
        }
        const args = match[2].split(',').map((s) => s.trim());
        if (args.length !== 2 || !IDENT_RE.test(args[0]) || !IDENT_RE.test(args[1])) {
          errors.push({
            line: lineNum,
            column: restCol + body.indexOf('(') + 1,
            message: "Expected exactly 2 identifiers: 'loss <kind>(<pred_id>, target)'",
          });
          continue;
        }
        const predId = args[0];
        const targetLabel = args[1];
        const predCol = restCol + body.indexOf(predId, body.indexOf('(') + 1);
        const targetCol = restCol + body.indexOf(targetLabel, body.indexOf(',') + 1);
        const lossId = 'loss';
        registerId(lossId, 'loss', lineNum, baseCol);
        lossEntry = {
          kind: 'loss',
          lossId,
          lossKind: lossName as LossKind,
          predId,
          predCol,
          targetLabel,
          targetCol,
          pos,
          line: lineNum,
          column: baseCol,
        };
        linesMeta.push({
          kind: 'loss',
          raw,
          lossId,
          lossKind: lossEntry.lossKind,
          predId,
          targetLabel,
          hadPos,
        });
        break;
      }

      case 'opt': {
        if (optimizer !== undefined) {
          errors.push({
            line: lineNum,
            column: baseCol,
            message: "Duplicate 'opt' directive; only 1 is allowed per file",
          });
          continue;
        }
        const match = /^([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)$/.exec(rest);
        if (!match) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: "Expected 'opt <sgd|momentum|adam|none>(lr=<float>)'",
          });
          continue;
        }
        const kindName = match[1];
        if (!OPTIMIZER_SET.has(kindName)) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: `Unknown optimizer '${kindName}'; expected one of: sgd, momentum, adam, none`,
          });
          continue;
        }
        const argInner = match[2].trim();
        const lrMatch = /^lr\s*=\s*(\S+)$/.exec(argInner);
        if (!lrMatch) {
          errors.push({
            line: lineNum,
            column: restCol + rest.indexOf('(') + 1,
            message: "Expected 'lr=<float>' inside optimizer parentheses",
          });
          continue;
        }
        const lr = parseFiniteFloat(lrMatch[1]);
        if (lr === null || lr < 0) {
          errors.push({
            line: lineNum,
            column: restCol + rest.indexOf(lrMatch[1], rest.indexOf('=')),
            message: `Invalid learning rate '${lrMatch[1]}'; expected non-negative finite float`,
          });
          continue;
        }
        optimizer = { kind: kindName as OptimizerKind, lr };
        linesMeta.push({ kind: 'opt', raw });
        break;
      }

      case 'query': {
        if (queryEntry !== undefined) {
          errors.push({
            line: lineNum,
            column: baseCol,
            message: "Duplicate 'query' directive; only 1 is allowed per file",
          });
          continue;
        }
        const arrowIdx = rest.indexOf('->');
        if (arrowIdx === -1) {
          errors.push({
            line: lineNum,
            column: restCol,
            message: "Expected 'query <in1>, <in2> -> <out1>'",
          });
          continue;
        }
        const leftStr = rest.slice(0, arrowIdx);
        const rightStr = rest.slice(arrowIdx + 2);
        const parseIdList = (
          str: string,
          startCol: number,
        ): Array<{ id: string; col: number }> | null => {
          const parts = str.split(',');
          const list: Array<{ id: string; col: number }> = [];
          let searchFrom = 0;
          let ok = true;
          for (const part of parts) {
            const name = part.trim();
            const offset = str.indexOf(part, searchFrom);
            const col = startCol + offset + (part.length - part.trimStart().length);
            searchFrom = offset + part.length;
            if (!IDENT_RE.test(name)) {
              errors.push({
                line: lineNum,
                column: col,
                message: `Invalid identifier '${name}' in query directive`,
              });
              ok = false;
              continue;
            }
            list.push({ id: name, col });
          }
          return ok && list.length > 0 ? list : null;
        };
        const qInputs = parseIdList(leftStr, restCol);
        const qOutputs = parseIdList(rightStr, restCol + arrowIdx + 2);
        if (!qInputs || !qOutputs) continue;
        queryEntry = { inputs: qInputs, outputs: qOutputs, line: lineNum };
        linesMeta.push({
          kind: 'query',
          raw,
          inputs: qInputs.map((x) => x.id),
          outputs: qOutputs.map((x) => x.id),
        });
        break;
      }

      default: {
        errors.push({
          line: lineNum,
          column: baseCol,
          message: `Unknown directive '${keyword}'`,
        });
      }
    }
  }

  if (view === undefined) {
    errors.push({
      line: 1,
      column: 1,
      message: "Missing required 'view <view_type>' directive",
    });
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  // Pass 2: Build concrete GraphNodes in declaration order, validating references and op shapes.
  const builtNodes = new Map<string, GraphNode>();
  const pendingOps: ParsedOpEntry[] = [];
  const entryLineMap = new Map<string, { line: number; column: number }>();

  for (const entry of nodeEntries) {
    entryLineMap.set(entry.id, { line: entry.line, column: entry.column });
    if (entry.kind === 'input') {
      builtNodes.set(entry.id, {
        id: entry.id,
        kind: 'input',
        output: entry.shape.length === 0 ? scalar(0) : zeros(entry.shape),
        pos: entry.pos,
      });
    } else if (entry.kind === 'const') {
      builtNodes.set(entry.id, {
        id: entry.id,
        kind: 'const',
        output: scalar(entry.value),
        pos: entry.pos,
      });
    } else if (entry.kind === 'param') {
      builtNodes.set(entry.id, {
        id: entry.id,
        kind: 'param',
        output: createTensor(entry.shape, entry.values),
        frozen: entry.frozen,
        pos: entry.pos,
      });
    } else if (entry.kind === 'neuron') {
      const inputs: NeuronInput[] = [];
      for (let idx = 0; idx < entry.connections.length; idx++) {
        const conn = entry.connections[idx];
        if (!declaredNodes.has(conn.sourceId)) {
          errors.push({
            line: entry.line,
            column: conn.col,
            message: `Neuron '${entry.id}' references unknown node '${conn.sourceId}'`,
          });
        }
        inputs.push({
          sourceId: conn.sourceId,
          weight: scalar(conn.weight),
          weightName: `w${idx}`,
        });
      }
      const neuron: NeuronNode = {
        id: entry.id,
        kind: 'neuron',
        activation: entry.activation,
        inputs,
        bias: scalar(entry.bias),
        frozen: entry.frozen,
        output: scalar(0),
        preActivation: 0,
        pos: entry.pos,
      };
      builtNodes.set(entry.id, neuron);
    } else {
      for (const arg of entry.inputIds) {
        if (!declaredNodes.has(arg.id)) {
          errors.push({
            line: entry.line,
            column: arg.col,
            message: `Op '${entry.id}' references unknown node '${arg.id}'`,
          });
        }
      }
      pendingOps.push(entry);
    }
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  // Resolve op nodes iteratively so out-of-order op declarations still infer shapes properly.
  let remaining = pendingOps;
  while (remaining.length > 0) {
    const nextRemaining: ParsedOpEntry[] = [];
    let progressed = false;
    for (const opEntry of remaining) {
      const allReady = opEntry.inputIds.every((arg) => builtNodes.has(arg.id));
      if (!allReady) {
        nextRemaining.push(opEntry);
        continue;
      }
      const inputShapes = opEntry.inputIds.map((arg) => builtNodes.get(arg.id)!.output.shape);
      const inferred = inferOpOutputShape(opEntry.op, inputShapes, opEntry);
      if ('error' in inferred) {
        errors.push(inferred.error);
        progressed = true;
        continue;
      }
      const opNode: OpNode = {
        id: opEntry.id,
        kind: 'op',
        op: opEntry.op,
        inputIds: opEntry.inputIds.map((arg) => arg.id),
        output: zeros(inferred.shape),
        pos: opEntry.pos,
      };
      builtNodes.set(opEntry.id, opNode);
      progressed = true;
    }
    if (!progressed) {
      const first = nextRemaining[0];
      errors.push({
        line: first.line,
        column: first.column,
        message: `Cycle detected involving op '${first.id}'`,
      });
      break;
    }
    remaining = nextRemaining;
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  // Preserve original declaration order when assembling ComputeGraph.nodes.
  const nodes: GraphNode[] = [];
  for (const entry of nodeEntries) {
    nodes.push(builtNodes.get(entry.id)!);
  }

  if (lossEntry) {
    entryLineMap.set(lossEntry.lossId, { line: lossEntry.line, column: lossEntry.column });
    const predNode = builtNodes.get(lossEntry.predId);
    if (!predNode) {
      errors.push({
        line: lossEntry.line,
        column: lossEntry.predCol,
        message: `Loss '${lossEntry.lossKind}' references unknown prediction node '${lossEntry.predId}'`,
      });
    } else {
      let targetId: string | undefined;
      if (lossEntry.targetLabel !== 'target') {
        const targetNode = builtNodes.get(lossEntry.targetLabel);
        if (!targetNode) {
          errors.push({
            line: lossEntry.line,
            column: lossEntry.targetCol,
            message: `Loss '${lossEntry.lossKind}' references unknown target node '${lossEntry.targetLabel}'`,
          });
        } else if (!shapeEquals(predNode.output.shape, targetNode.output.shape)) {
          errors.push({
            line: lossEntry.line,
            column: lossEntry.targetCol,
            message: `Loss '${lossEntry.lossKind}' shape mismatch between '${predNode.id}' [${predNode.output.shape.join(', ')}] and '${targetNode.id}' [${targetNode.output.shape.join(', ')}]`,
          });
        } else {
          targetId = targetNode.id;
        }
      }
      if (errors.length === 0) {
        const lossNode: LossNode = {
          id: lossEntry.lossId,
          kind: 'loss',
          lossKind: lossEntry.lossKind,
          predId: lossEntry.predId,
          targetId,
          target: zeros(predNode.output.shape),
          output: scalar(0),
          pos: lossEntry.pos,
        };
        nodes.push(lossNode);
      }
    }
  }

  let query: { inputs: string[]; outputs: string[] } | undefined;
  if (queryEntry) {
    for (const qIn of queryEntry.inputs) {
      const node = builtNodes.get(qIn.id);
      if (!node) {
        errors.push({
          line: queryEntry.line,
          column: qIn.col,
          message: `Query input '${qIn.id}' does not match any declared node`,
        });
      } else if (node.kind !== 'input') {
        errors.push({
          line: queryEntry.line,
          column: qIn.col,
          message: `Query input '${qIn.id}' must be an 'in' node (got '${node.kind}')`,
        });
      }
    }
    for (const qOut of queryEntry.outputs) {
      if (!builtNodes.has(qOut.id)) {
        errors.push({
          line: queryEntry.line,
          column: qOut.col,
          message: `Query output '${qOut.id}' does not match any declared node`,
        });
      }
    }
    query = {
      inputs: queryEntry.inputs.map((x) => x.id),
      outputs: queryEntry.outputs.map((x) => x.id),
    };
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  const graph: ComputeGraph = {
    view: view!,
    dataset,
    query,
    nodes,
  };

  try {
    topologicalSort(graph);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const firstNeuron = nodeEntries.find((e) => e.kind === 'neuron' || e.kind === 'op');
    return {
      ok: false,
      errors: [
        {
          line: firstNeuron?.line ?? 1,
          column: firstNeuron?.column ?? 1,
          message,
        },
      ],
    };
  }

  return {
    ok: true,
    doc: {
      view: view!,
      dataset,
      graph,
      optimizer: optimizer ?? { kind: 'adam', lr: 0.05 },
      query,
      lines: linesMeta,
    },
  };
}
