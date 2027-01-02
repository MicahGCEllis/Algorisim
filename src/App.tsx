import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { applyLayout } from './algo/layout';
import {
  type AlgoDocument,
  type AlgoParseError,
  parseAlgo,
} from './algo/parser';
import { serializeAlgo } from './algo/serializer';
import { getToyDataset } from './datasets/toyDatasets';
import {
  type DatasetSample,
  GraphRunner,
  type GraphNode,
  type LossNode,
  type NodePosition,
  type StepTrace,
  topologicalSort,
} from './engine/graph';
import { scalar } from './engine/tensor';
import SchematicCanvas from './ui/canvas/SchematicCanvas';
import LeftPane, { type LeftTab, type PaletteBlockSpec } from './ui/panels/LeftPane';
import RightPane, { type SelectedWireRef } from './ui/panels/RightPane';
import TopBar, { type StudioTheme, type StudioTool } from './ui/panels/TopBar';
import { DEFAULT_PRESET_ID, getPresetById } from './ui/presets';

interface ParsedInit {
  doc: AlgoDocument | null;
  errors: AlgoParseError[];
  inputValues: Record<string, number>;
  samples: DatasetSample[];
}

function loadDatasetSafe(datasetName?: string): DatasetSample[] {
  if (!datasetName) return [];
  try {
    return getToyDataset(datasetName);
  } catch {
    return [];
  }
}

function buildInitialInputs(
  doc: AlgoDocument | null,
  samples: readonly DatasetSample[],
  existing?: Record<string, number>,
): Record<string, number> {
  const out: Record<string, number> = {};
  if (!doc) return out;
  const firstSample = samples[0];
  for (const node of doc.graph.nodes) {
    if (node.kind !== 'input') continue;
    if (existing && existing[node.id] !== undefined) {
      out[node.id] = existing[node.id];
    } else if (firstSample && typeof firstSample.inputs[node.id] === 'number') {
      out[node.id] = firstSample.inputs[node.id] as number;
    } else if (node.id === 'x1') {
      out[node.id] = 1;
    } else {
      out[node.id] = 0;
    }
  }
  return out;
}

function findMatchingSample(
  inputValues: Record<string, number>,
  samples: readonly DatasetSample[],
  inputIds: readonly string[],
): DatasetSample | null {
  if (inputIds.length === 0) return null;
  for (const sample of samples) {
    let matched = true;
    for (const id of inputIds) {
      const sampleVal = sample.inputs[id];
      const currentVal = inputValues[id] ?? 0;
      if (typeof sampleVal !== 'number' || Math.abs(sampleVal - currentVal) > 1e-4) {
        matched = false;
        break;
      }
    }
    if (matched) return sample;
  }
  return null;
}

function evaluateForwardPreview(
  runner: GraphRunner | null,
  doc: AlgoDocument | null,
  inputValues: Record<string, number>,
  samples: readonly DatasetSample[],
): number | null {
  if (!runner || !doc) return null;
  const sampleInputs: Record<string, number> = {};
  const scalarInputIds: string[] = [];
  for (const node of doc.graph.nodes) {
    if (node.kind === 'input' && node.output.data.length === 1) {
      sampleInputs[node.id] = inputValues[node.id] ?? node.output.data[0] ?? 0;
      scalarInputIds.push(node.id);
    }
  }
  const lossNode = doc.graph.nodes.find((n): n is LossNode => n.kind === 'loss');
  const matchedSample = findMatchingSample(sampleInputs, samples, scalarInputIds);
  const previewTarget = matchedSample?.target ?? samples[0]?.target;
  try {
    if (lossNode && !lossNode.targetId && previewTarget !== undefined) {
      return runner.forward({ inputs: sampleInputs, target: previewTarget });
    }
    if (lossNode && lossNode.targetId) {
      return runner.forward({ inputs: sampleInputs });
    }
    runner.predict(sampleInputs);
    return null;
  } catch {
    // Fallback for partially wired / non-standard graphs.
    try {
      runner.predict(sampleInputs);
    } catch {
      // Ignore preview evaluation error so editing stays responsive.
    }
    return null;
  }
}

function initFromSource(source: string): ParsedInit {
  const res = parseAlgo(source);
  if (!res.ok) {
    return { doc: null, errors: res.errors, inputValues: {}, samples: [] };
  }
  applyLayout(res.doc.graph);
  const samples = loadDatasetSafe(res.doc.dataset);
  const inputValues = buildInitialInputs(res.doc, samples);
  // Seed XOR nicely with (1, 0) so wires show vibrant positive & zero contrast on load.
  if (res.doc.dataset === 'xor' && inputValues.x1 !== undefined && inputValues.x2 !== undefined) {
    inputValues.x1 = 1;
    inputValues.x2 = 0;
  }
  return { doc: res.doc, errors: [], inputValues, samples };
}

function nextUniqueId(graph: AlgoDocument['graph'], prefix: string): string {
  const used = new Set(graph.nodes.map((n) => n.id));
  let idx = 1;
  while (used.has(`${prefix}${idx}`)) idx += 1;
  return `${prefix}${idx}`;
}

export default function App() {
  const initialPreset = getPresetById(DEFAULT_PRESET_ID);
  const initialParsed = useMemo(() => initFromSource(initialPreset.source), [initialPreset.source]);

  const [theme, setTheme] = useState<StudioTheme>('light');
  const [tool, setTool] = useState<StudioTool>('poke');
  const [leftTab, setLeftTab] = useState<LeftTab>('code');
  const [presetId, setPresetId] = useState<string>(DEFAULT_PRESET_ID);

  const [algoText, setAlgoText] = useState<string>(initialPreset.source);
  const [doc, setDoc] = useState<AlgoDocument | null>(initialParsed.doc);
  const [parseErrors, setParseErrors] = useState<AlgoParseError[]>(initialParsed.errors);
  const [datasetSamples, setDatasetSamples] = useState<DatasetSample[]>(initialParsed.samples);
  const [inputValues, setInputValues] = useState<Record<string, number>>(initialParsed.inputValues);
  const [hasManualPositions, setHasManualPositions] = useState<boolean>(false);

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedWire, setSelectedWire] = useState<SelectedWireRef | null>(null);

  const [epoch, setEpoch] = useState(0);
  const [lastLoss, setLastLoss] = useState<number | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(6);

  const [traceHistory, setTraceHistory] = useState<StepTrace[]>([]);
  const [traceIndex, setTraceIndex] = useState(-1);

  const [queryInputs, setQueryInputs] = useState<Record<string, string>>({});
  const [queryResult, setQueryResult] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<{ text: string; tone: 'info' | 'error' } | null>(
    null,
  );

  const [fitTrigger, setFitTrigger] = useState(0);
  const [revision, setRevision] = useState(0);

  const runnerRef = useRef<GraphRunner | null>(null);
  const statusTimerRef = useRef<number | null>(null);

  const flashStatus = useCallback((text: string, tone: 'info' | 'error' = 'info') => {
    setStatusMessage({ text, tone });
    if (statusTimerRef.current !== null) {
      window.clearTimeout(statusTimerRef.current);
    }
    statusTimerRef.current = window.setTimeout(() => {
      setStatusMessage(null);
      statusTimerRef.current = null;
    }, 3200);
  }, []);

  // Sync theme attribute on <html> so CSS variables flip atomically.
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  // Rebuild GraphRunner when initial doc mounts.
  useEffect(() => {
    if (!doc) {
      runnerRef.current = null;
      return;
    }
    if (!runnerRef.current || runnerRef.current.graph !== doc.graph) {
      const runner = new GraphRunner(doc.graph, doc.optimizer);
      runnerRef.current = runner;
      const previewLoss = evaluateForwardPreview(runner, doc, inputValues, datasetSamples);
      setLastLoss(previewLoss);
      setRevision((r) => r + 1);
    }
  }, [doc, datasetSamples, inputValues]);

  const rebuildRunnerAndPreview = useCallback(
    (nextDoc: AlgoDocument, nextInputs: Record<string, number>, nextSamples: readonly DatasetSample[]) => {
      const runner = new GraphRunner(nextDoc.graph, nextDoc.optimizer);
      runnerRef.current = runner;
      const previewLoss = evaluateForwardPreview(runner, nextDoc, nextInputs, nextSamples);
      setLastLoss(previewLoss);
      setTraceHistory([]);
      setTraceIndex(-1);
      setRevision((r) => r + 1);
    },
    [],
  );

  const loadPreset = useCallback(
    (nextPresetId: string) => {
      const preset = getPresetById(nextPresetId);
      setIsPlaying(false);
      setPresetId(preset.id);
      setAlgoText(preset.source);
      setHasManualPositions(false);
      setSelectedNodeId(null);
      setSelectedWire(null);
      setEpoch(0);
      setQueryInputs({});
      setQueryResult(null);

      const init = initFromSource(preset.source);
      setDoc(init.doc);
      setParseErrors(init.errors);
      setDatasetSamples(init.samples);
      setInputValues(init.inputValues);
      if (init.doc) {
        rebuildRunnerAndPreview(init.doc, init.inputValues, init.samples);
      }
      setFitTrigger((t) => t + 1);
    },
    [rebuildRunnerAndPreview],
  );

  const commitDocToText = useCallback(
    (nextDoc: AlgoDocument, forceIncludePositions?: boolean) => {
      const includePositions = forceIncludePositions ?? hasManualPositions;
      if (forceIncludePositions) {
        setHasManualPositions(true);
      }
      try {
        const serialized = serializeAlgo(nextDoc, { includePositions });
        setAlgoText(serialized);
        setParseErrors([]);
      } catch (err) {
        flashStatus(err instanceof Error ? err.message : 'Serialization error', 'error');
      }
    },
    [hasManualPositions, flashStatus],
  );

  const handleAlgoTextChange = useCallback(
    (nextText: string) => {
      setAlgoText(nextText);
      const res = parseAlgo(nextText);
      if (!res.ok) {
        setParseErrors(res.errors);
        return;
      }

      const prevPosMap = new Map<string, NodePosition>();
      if (doc) {
        for (const n of doc.graph.nodes) {
          if (n.pos) prevPosMap.set(n.id, n.pos);
        }
      }
      const textHadExplicitPos = nextText.includes('@(');
      if (!textHadExplicitPos) {
        for (const n of res.doc.graph.nodes) {
          if (!n.pos && hasManualPositions && prevPosMap.has(n.id)) {
            n.pos = { ...prevPosMap.get(n.id)! };
          }
        }
      } else {
        setHasManualPositions(true);
      }
      applyLayout(res.doc.graph);

      const nextSamples = loadDatasetSafe(res.doc.dataset);
      const nextInputs = buildInitialInputs(res.doc, nextSamples, inputValues);

      setParseErrors([]);
      setDoc(res.doc);
      setDatasetSamples(nextSamples);
      setInputValues(nextInputs);
      if (selectedNodeId && !res.doc.graph.nodes.some((n) => n.id === selectedNodeId)) {
        setSelectedNodeId(null);
      }
      if (
        selectedWire &&
        (!res.doc.graph.nodes.some((n) => n.id === selectedWire.sourceId) ||
          !res.doc.graph.nodes.some((n) => n.id === selectedWire.targetId))
      ) {
        setSelectedWire(null);
      }
      rebuildRunnerAndPreview(res.doc, nextInputs, nextSamples);
    },
    [doc, hasManualPositions, inputValues, selectedNodeId, selectedWire, rebuildRunnerAndPreview],
  );

  const handlePokeInput = useCallback(
    (nodeId: string) => {
      if (!doc || !runnerRef.current) return;
      const current = inputValues[nodeId] ?? 0;
      let next = 0;
      if (doc.view === 'regression_1d') {
        const cycle = [-1, -0.5, 0, 0.5, 1];
        const idx = cycle.findIndex((v) => Math.abs(v - current) < 0.01);
        next = cycle[(idx + 1) % cycle.length];
      } else {
        next = current > 0.5 ? 0 : 1;
      }
      const nextInputs = { ...inputValues, [nodeId]: next };
      setInputValues(nextInputs);
      const previewLoss = evaluateForwardPreview(runnerRef.current, doc, nextInputs, datasetSamples);
      setLastLoss(previewLoss);
      setRevision((r) => r + 1);
    },
    [doc, inputValues, datasetSamples],
  );

  const handleChangeInputValue = useCallback(
    (nodeId: string, value: number) => {
      if (!doc || !runnerRef.current) return;
      const nextInputs = { ...inputValues, [nodeId]: value };
      setInputValues(nextInputs);
      const previewLoss = evaluateForwardPreview(runnerRef.current, doc, nextInputs, datasetSamples);
      setLastLoss(previewLoss);
      setRevision((r) => r + 1);
    },
    [doc, inputValues, datasetSamples],
  );

  const handleMoveNodeCommit = useCallback(
    (nodeId: string, pos: NodePosition) => {
      if (!doc) return;
      const node = doc.graph.nodes.find((n) => n.id === nodeId);
      if (!node) return;
      node.pos = { x: pos.x, y: pos.y };
      commitDocToText(doc, true);
      setRevision((r) => r + 1);
    },
    [doc, commitDocToText],
  );

  const handleConnectWire = useCallback(
    (sourceId: string, targetId: string) => {
      if (!doc) return;
      const target = doc.graph.nodes.find((n) => n.id === targetId);
      if (!target) return;

      if (target.kind === 'neuron') {
        if (target.inputs.some((inp) => inp.sourceId === sourceId)) {
          flashStatus(`Wire ${sourceId} → ${targetId} already exists`, 'info');
          return;
        }
        const added = { sourceId, weight: scalar(0.5), weightName: `w${target.inputs.length}` };
        target.inputs.push(added);
        try {
          topologicalSort(doc.graph);
        } catch {
          target.inputs.pop();
          flashStatus(`Cannot connect ${sourceId} → ${targetId}: creates a cycle`, 'error');
          return;
        }
        rebuildRunnerAndPreview(doc, inputValues, datasetSamples);
        commitDocToText(doc);
        flashStatus(`Connected ${sourceId} → ${targetId} (w=0.50)`, 'info');
        return;
      }

      if (target.kind === 'loss') {
        const prevPred = target.predId;
        target.predId = sourceId;
        try {
          topologicalSort(doc.graph);
        } catch {
          target.predId = prevPred;
          flashStatus(`Cannot connect ${sourceId} → ${targetId}: creates a cycle`, 'error');
          return;
        }
        rebuildRunnerAndPreview(doc, inputValues, datasetSamples);
        commitDocToText(doc);
        flashStatus(`Connected loss prediction to ${sourceId}`, 'info');
        return;
      }

      if (target.kind === 'op') {
        const isUnary =
          target.op === 'square' ||
          target.op === 'sqrt' ||
          target.op === 'sum' ||
          target.op === 'mean' ||
          target.op === 'relu' ||
          target.op === 'sigmoid' ||
          target.op === 'tanh' ||
          target.op === 'gelu' ||
          target.op === 'linear';
        const prevIds = [...target.inputIds];
        if (isUnary) {
          target.inputIds = [sourceId];
        } else if (target.inputIds.length < 2) {
          target.inputIds.push(sourceId);
        } else {
          target.inputIds = [target.inputIds[1], sourceId];
        }
        try {
          topologicalSort(doc.graph);
        } catch {
          target.inputIds = prevIds;
          flashStatus(`Cannot connect ${sourceId} → ${targetId}: creates a cycle`, 'error');
          return;
        }
        rebuildRunnerAndPreview(doc, inputValues, datasetSamples);
        commitDocToText(doc);
        flashStatus(`Wired ${sourceId} → ${targetId}`, 'info');
      }
    },
    [doc, inputValues, datasetSamples, rebuildRunnerAndPreview, commitDocToText, flashStatus],
  );

  const handleDeleteSelectedWire = useCallback(() => {
    if (!doc || !selectedWire) return;
    const target = doc.graph.nodes.find((n) => n.id === selectedWire.targetId);
    if (!target) return;

    if (target.kind === 'neuron') {
      if (target.inputs.length <= 1) {
        flashStatus(
          `Neuron '${target.id}' needs at least 1 input wire; delete the neuron instead.`,
          'error',
        );
        return;
      }
      target.inputs.splice(selectedWire.targetPortIndex, 1);
      target.inputs.forEach((inp, i) => {
        inp.weightName = `w${i}`;
      });
      setSelectedWire(null);
      rebuildRunnerAndPreview(doc, inputValues, datasetSamples);
      commitDocToText(doc);
      flashStatus(`Removed wire ${selectedWire.sourceId} → ${selectedWire.targetId}`, 'info');
      return;
    }

    flashStatus(
      `Cannot leave '${target.id}' (${target.kind}) without required input wires; delete the node or rewire it.`,
      'error',
    );
  }, [doc, selectedWire, inputValues, datasetSamples, rebuildRunnerAndPreview, commitDocToText, flashStatus]);

  const handleDeleteSelectedNode = useCallback(() => {
    if (!doc || !selectedNodeId) return;
    const dependents: string[] = [];
    for (const node of doc.graph.nodes) {
      if (node.id === selectedNodeId) continue;
      if (node.kind === 'neuron' && node.inputs.some((i) => i.sourceId === selectedNodeId)) {
        dependents.push(node.id);
      } else if (node.kind === 'op' && node.inputIds.includes(selectedNodeId)) {
        dependents.push(node.id);
      } else if (
        node.kind === 'loss' &&
        (node.predId === selectedNodeId || node.targetId === selectedNodeId)
      ) {
        dependents.push(node.id);
      }
    }

    if (dependents.length > 0) {
      flashStatus(
        `Cannot delete '${selectedNodeId}': still used by ${dependents.join(', ')}`,
        'error',
      );
      return;
    }

    doc.graph.nodes = doc.graph.nodes.filter((n) => n.id !== selectedNodeId);
    if (doc.query) {
      const nextQIn = doc.query.inputs.filter((id) => id !== selectedNodeId);
      const nextQOut = doc.query.outputs.filter((id) => id !== selectedNodeId);
      doc.query = nextQIn.length > 0 && nextQOut.length > 0
        ? { inputs: nextQIn, outputs: nextQOut }
        : undefined;
      doc.graph.query = doc.query;
    }

    const nextInputs = { ...inputValues };
    delete nextInputs[selectedNodeId];
    setInputValues(nextInputs);
    setSelectedNodeId(null);
    setSelectedWire(null);
    rebuildRunnerAndPreview(doc, nextInputs, datasetSamples);
    commitDocToText(doc);
    flashStatus(`Deleted node '${selectedNodeId}'`, 'info');
  }, [doc, selectedNodeId, inputValues, datasetSamples, rebuildRunnerAndPreview, commitDocToText, flashStatus]);

  const handleAddBlock = useCallback(
    (spec: PaletteBlockSpec) => {
      if (!doc) return;
      const nonLossNodes = doc.graph.nodes.filter((n) => n.kind !== 'loss');
      const scalarSource =
        nonLossNodes.find((n) => n.output.shape.length === 0 && n.kind === 'input') ??
        nonLossNodes.find((n) => n.output.shape.length === 0);

      let newNode: GraphNode | null = null;
      if (spec.kind === 'input') {
        const id = nextUniqueId(doc.graph, 'x');
        newNode = { id, kind: 'input', output: scalar(0) };
      } else if (spec.kind === 'const') {
        const id = nextUniqueId(doc.graph, 'c');
        newNode = { id, kind: 'const', output: scalar(1) };
      } else if (spec.kind === 'neuron') {
        if (!scalarSource) {
          flashStatus('Add an Input or Constant block first before adding a neuron.', 'error');
          return;
        }
        const id = nextUniqueId(doc.graph, 'n');
        newNode = {
          id,
          kind: 'neuron',
          activation: spec.activation,
          inputs: [{ sourceId: scalarSource.id, weight: scalar(0.5), weightName: 'w0' }],
          bias: scalar(0),
          output: scalar(0),
          preActivation: 0,
        };
      } else if (spec.kind === 'op') {
        if (!scalarSource) {
          flashStatus('Add an Input or Constant block first before adding an op.', 'error');
          return;
        }
        const id = nextUniqueId(doc.graph, 'op');
        const unary = spec.op === 'square' || spec.op === 'sqrt';
        const secondSource =
          nonLossNodes.filter((n) => n.output.shape.length === 0)[1] ?? scalarSource;
        newNode = {
          id,
          kind: 'op',
          op: spec.op,
          inputIds: unary ? [scalarSource.id] : [scalarSource.id, secondSource.id],
          output: scalar(0),
        };
      }

      if (!newNode) return;
      const lossIdx = doc.graph.nodes.findIndex((n) => n.kind === 'loss');
      if (lossIdx >= 0) {
        doc.graph.nodes.splice(lossIdx, 0, newNode);
      } else {
        doc.graph.nodes.push(newNode);
      }

      applyLayout(doc.graph, { respectManualPositions: hasManualPositions });
      const nextInputs =
        newNode.kind === 'input'
          ? { ...inputValues, [newNode.id]: 0 }
          : inputValues;
      setInputValues(nextInputs);
      setTool('edit');
      setSelectedNodeId(newNode.id);
      setSelectedWire(null);
      rebuildRunnerAndPreview(doc, nextInputs, datasetSamples);
      commitDocToText(doc);
      flashStatus(`Added ${spec.label} block '${newNode.id}'`, 'info');
    },
    [doc, hasManualPositions, inputValues, datasetSamples, rebuildRunnerAndPreview, commitDocToText, flashStatus],
  );

  const handleChangeConstValue = useCallback(
    (nodeId: string, value: number) => {
      if (!doc) return;
      const node = doc.graph.nodes.find((n) => n.id === nodeId);
      if (!node || node.kind !== 'const') return;
      node.output.data[0] = value;
      if (runnerRef.current) {
        setLastLoss(evaluateForwardPreview(runnerRef.current, doc, inputValues, datasetSamples));
      }
      commitDocToText(doc);
      setRevision((r) => r + 1);
    },
    [doc, inputValues, datasetSamples, commitDocToText],
  );

  const handleChangeNeuronWeight = useCallback(
    (nodeId: string, weightIndex: number, value: number) => {
      if (!doc) return;
      const node = doc.graph.nodes.find((n) => n.id === nodeId);
      if (!node || node.kind !== 'neuron' || !node.inputs[weightIndex]) return;
      node.inputs[weightIndex].weight.data[0] = value;
      if (runnerRef.current) {
        setLastLoss(evaluateForwardPreview(runnerRef.current, doc, inputValues, datasetSamples));
      }
      commitDocToText(doc);
      setRevision((r) => r + 1);
    },
    [doc, inputValues, datasetSamples, commitDocToText],
  );

  const handleChangeNeuronBias = useCallback(
    (nodeId: string, value: number) => {
      if (!doc) return;
      const node = doc.graph.nodes.find((n) => n.id === nodeId);
      if (!node || node.kind !== 'neuron') return;
      node.bias.data[0] = value;
      if (runnerRef.current) {
        setLastLoss(evaluateForwardPreview(runnerRef.current, doc, inputValues, datasetSamples));
      }
      commitDocToText(doc);
      setRevision((r) => r + 1);
    },
    [doc, inputValues, datasetSamples, commitDocToText],
  );

  const handleToggleNodeFrozen = useCallback(
    (nodeId: string, frozen: boolean) => {
      if (!doc) return;
      const node = doc.graph.nodes.find((n) => n.id === nodeId);
      if (!node || node.kind !== 'neuron') return;
      node.frozen = frozen || undefined;
      commitDocToText(doc);
      setRevision((r) => r + 1);
    },
    [doc, commitDocToText],
  );

  const handleFormatAlgo = useCallback(() => {
    if (!doc || parseErrors.length > 0) return;
    commitDocToText(doc);
    flashStatus('Formatted .algo blueprint', 'info');
  }, [doc, parseErrors.length, commitDocToText, flashStatus]);

  const handleAutoLayout = useCallback(() => {
    if (!doc) return;
    for (const node of doc.graph.nodes) {
      node.pos = undefined;
    }
    applyLayout(doc.graph, { respectManualPositions: false });
    setHasManualPositions(false);
    commitDocToText(doc, false);
    setFitTrigger((t) => t + 1);
    setRevision((r) => r + 1);
    flashStatus('Applied topological auto-layout', 'info');
  }, [doc, commitDocToText, flashStatus]);

  const canTrain = Boolean(
    doc && datasetSamples.length > 0 && doc.graph.nodes.some((n) => n.kind === 'loss'),
  );

  const handleStepEpoch = useCallback(() => {
    if (!doc || !runnerRef.current || !canTrain) return;
    try {
      const metrics = runnerRef.current.trainEpoch(datasetSamples);
      evaluateForwardPreview(runnerRef.current, doc, inputValues, datasetSamples);
      setEpoch(runnerRef.current.epoch);
      setLastLoss(metrics.avgLoss);
      commitDocToText(doc);
      setRevision((r) => r + 1);
    } catch (err) {
      setIsPlaying(false);
      flashStatus(err instanceof Error ? err.message : 'Training error', 'error');
    }
  }, [doc, canTrain, datasetSamples, commitDocToText, flashStatus]);

  // Continuous play interval controlled by topbar speed slider.
  useEffect(() => {
    if (!isPlaying || !canTrain) return;
    const intervalMs = Math.max(40, Math.round(1000 / speed));
    const id = window.setInterval(() => {
      handleStepEpoch();
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [isPlaying, speed, canTrain, handleStepEpoch]);

  const handleStepNode = useCallback(() => {
    if (!doc || !runnerRef.current) return;
    setIsPlaying(false);
    const runner = runnerRef.current;

    if (runner.phase === 'done' || runner.getTraceHistory().length === 0) {
      const sampleInputs: Record<string, number> = {};
      const scalarInputIds: string[] = [];
      for (const n of doc.graph.nodes) {
        if (n.kind === 'input' && n.output.data.length === 1) {
          sampleInputs[n.id] = inputValues[n.id] ?? 0;
          scalarInputIds.push(n.id);
        }
      }
      const lossNode = doc.graph.nodes.find((n): n is LossNode => n.kind === 'loss');
      const matchedSample = findMatchingSample(sampleInputs, datasetSamples, scalarInputIds);
      const stepTarget = matchedSample?.target ?? datasetSamples[0]?.target ?? 0;
      try {
        runner.resetMicroStep({
          inputs: sampleInputs,
          target: lossNode && !lossNode.targetId ? stepTarget : undefined,
        });
      } catch (err) {
        flashStatus(err instanceof Error ? err.message : 'Cannot step graph', 'error');
        return;
      }
    }

    const trace = runner.stepNextNode();
    if (!trace) return;
    const nextHistory = [...runner.getTraceHistory()];
    setTraceHistory(nextHistory);
    setTraceIndex(nextHistory.length - 1);
    setSelectedNodeId(trace.nodeId);
    setSelectedWire(null);
    setRevision((r) => r + 1);
  }, [doc, inputValues, datasetSamples, flashStatus]);

  const handleStepBack = useCallback(() => {
    if (traceIndex <= 0) return;
    const nextIdx = traceIndex - 1;
    setTraceIndex(nextIdx);
    const prevTrace = traceHistory[nextIdx];
    if (prevTrace) {
      setSelectedNodeId(prevTrace.nodeId);
    }
  }, [traceIndex, traceHistory]);

  const handleRunQuery = useCallback(() => {
    if (!doc || !runnerRef.current) return;
    const inputNodes = doc.graph.nodes.filter((n) => n.kind === 'input');
    const qInIds = doc.query?.inputs ?? inputNodes.map((n) => n.id);
    const nextInputs = { ...inputValues };
    const sampleInputs: Record<string, number> = {};
    for (const id of qInIds) {
      const raw = queryInputs[id];
      const val = raw !== undefined && raw.trim() !== '' ? Number(raw) : inputValues[id] ?? 0;
      if (!Number.isFinite(val)) {
        flashStatus(`Invalid query value for '${id}'`, 'error');
        return;
      }
      sampleInputs[id] = val;
      nextInputs[id] = val;
    }
    try {
      const outArr = runnerRef.current.predict(sampleInputs);
      setInputValues(nextInputs);
      setQueryResult(outArr.length === 1 ? outArr[0].toFixed(4) : Array.from(outArr, (v) => v.toFixed(3)).join(', '));
      setRevision((r) => r + 1);
    } catch (err) {
      flashStatus(err instanceof Error ? err.message : 'Query error', 'error');
    }
  }, [doc, inputValues, queryInputs, flashStatus]);

  // Global keyboard shortcuts (ignored when typing inside inputs/textarea).
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === '1') {
        setTool('poke');
      } else if (e.key === '2') {
        setTool('edit');
      } else if (e.key === 'Escape') {
        setSelectedNodeId(null);
        setSelectedWire(null);
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        if (selectedWire) {
          e.preventDefault();
          handleDeleteSelectedWire();
        } else if (selectedNodeId) {
          e.preventDefault();
          handleDeleteSelectedNode();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedWire, selectedNodeId, handleDeleteSelectedWire, handleDeleteSelectedNode]);

  const activeTrace = traceIndex >= 0 ? traceHistory[traceIndex] ?? null : null;

  return (
    <div className="studio-shell">
      <TopBar
        presetId={presetId}
        onSelectPreset={loadPreset}
        tool={tool}
        onSelectTool={setTool}
        isPlaying={isPlaying}
        onTogglePlay={() => setIsPlaying((p) => !p)}
        onStepNode={handleStepNode}
        onStepBack={handleStepBack}
        canStepBack={traceIndex > 0}
        onStepEpoch={handleStepEpoch}
        onReset={() => loadPreset(presetId)}
        canTrain={canTrain}
        speed={speed}
        onChangeSpeed={setSpeed}
        epoch={epoch}
        loss={lastLoss}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
      />
      <div className="studio-body">
        <LeftPane
          activeTab={leftTab}
          onChangeTab={setLeftTab}
          algoText={algoText}
          onChangeAlgoText={handleAlgoTextChange}
          parseErrors={parseErrors}
          onAddBlock={handleAddBlock}
          onFormatAlgo={handleFormatAlgo}
          onAutoLayout={handleAutoLayout}
        />
        <SchematicCanvas
          graph={doc?.graph ?? null}
          tool={tool}
          selectedNodeId={selectedNodeId}
          selectedWire={selectedWire}
          activeStepNodeId={activeTrace?.nodeId ?? null}
          activeStepPhase={activeTrace?.phase ?? null}
          fitTrigger={fitTrigger}
          revision={revision}
          statusMessage={statusMessage}
          onSelectNode={setSelectedNodeId}
          onSelectWire={setSelectedWire}
          onPokeInput={handlePokeInput}
          onMoveNodeCommit={handleMoveNodeCommit}
          onConnectWire={handleConnectWire}
        />
        <RightPane
          doc={doc}
          datasetSamples={datasetSamples}
          selectedNodeId={selectedNodeId}
          selectedWire={selectedWire}
          lastTrace={activeTrace}
          inputValues={inputValues}
          queryInputs={queryInputs}
          queryResult={queryResult}
          onChangeInputValue={handleChangeInputValue}
          onChangeConstValue={handleChangeConstValue}
          onChangeNeuronWeight={handleChangeNeuronWeight}
          onChangeNeuronBias={handleChangeNeuronBias}
          onToggleNodeFrozen={handleToggleNodeFrozen}
          onDeleteSelectedWire={handleDeleteSelectedWire}
          onDeleteSelectedNode={handleDeleteSelectedNode}
          onChangeQueryInput={(id, raw) =>
            setQueryInputs((prev) => ({ ...prev, [id]: raw }))
          }
          onRunQuery={handleRunQuery}
          revision={revision}
        />
      </div>
    </div>
  );
}
