import { useEffect, useState } from 'react';
import { type AlgoDocument } from '../../algo/parser';
import { type DatasetSample, type GraphNode, type StepTrace } from '../../engine/graph';
import { formatNumber, formatTensorSummary } from '../../engine/tensor';

export interface SelectedWireRef {
  id: string;
  sourceId: string;
  targetId: string;
  targetPortIndex: number;
}

export interface RightPaneProps {
  doc: AlgoDocument | null;
  datasetSamples: readonly DatasetSample[];
  selectedNodeId: string | null;
  selectedWire: SelectedWireRef | null;
  lastTrace: StepTrace | null;
  inputValues: Record<string, number>;
  queryInputs: Record<string, string>;
  queryResult: string | null;
  onChangeInputValue: (nodeId: string, value: number) => void;
  onChangeConstValue: (nodeId: string, value: number) => void;
  onChangeNeuronWeight: (nodeId: string, weightIndex: number, value: number) => void;
  onChangeNeuronBias: (nodeId: string, value: number) => void;
  onToggleNodeFrozen: (nodeId: string, frozen: boolean) => void;
  onDeleteSelectedWire: () => void;
  onDeleteSelectedNode: () => void;
  onChangeQueryInput: (inputId: string, raw: string) => void;
  onRunQuery: () => void;
  // Bump key to force-refresh values derived directly from mutable Float32Array tensors
  revision: number;
}

function getSelectedNode(doc: AlgoDocument | null, id: string | null): GraphNode | null {
  if (!doc || !id) return null;
  return doc.graph.nodes.find((n) => n.id === id) ?? null;
}

function formatNumericInput(val: number): string {
  if (!Number.isFinite(val)) return String(val);
  return String(Number(val.toFixed(4)));
}

function BufferedNumericInput({
  id,
  value,
  onCommit,
  step = '0.1',
  ariaLabel,
}: {
  id: string;
  value: number;
  onCommit: (next: number) => void;
  step?: string;
  ariaLabel: string;
}) {
  const [draft, setDraft] = useState(() => formatNumericInput(value));
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) {
      setDraft(formatNumericInput(value));
    }
  }, [value, focused]);

  const commitIfValid = (raw: string) => {
    const parsed = Number(raw);
    if (raw.trim() !== '' && Number.isFinite(parsed)) {
      onCommit(parsed);
    }
  };

  return (
    <input
      id={id}
      type="number"
      step={step}
      className="num-input"
      aria-label={ariaLabel}
      value={draft}
      onFocus={() => setFocused(true)}
      onBlur={() => {
        setFocused(false);
        const parsed = Number(draft);
        if (draft.trim() !== '' && Number.isFinite(parsed)) {
          onCommit(parsed);
          setDraft(formatNumericInput(parsed));
        } else {
          setDraft(formatNumericInput(value));
        }
      }}
      onChange={(e) => {
        setDraft(e.target.value);
        commitIfValid(e.target.value);
      }}
    />
  );
}

export default function RightPane({
  doc,
  datasetSamples,
  selectedNodeId,
  selectedWire,
  lastTrace,
  inputValues,
  queryInputs,
  queryResult,
  onChangeInputValue,
  onChangeConstValue,
  onChangeNeuronWeight,
  onChangeNeuronBias,
  onToggleNodeFrozen,
  onDeleteSelectedWire,
  onDeleteSelectedNode,
  onChangeQueryInput,
  onRunQuery,
}: RightPaneProps) {
  const node = getSelectedNode(doc, selectedNodeId);
  const inputNodes = doc ? doc.graph.nodes.filter((n) => n.kind === 'input') : [];
  const queryInputIds = doc?.query?.inputs ?? inputNodes.map((n) => n.id);
  const queryOutputIds = doc?.query?.outputs ?? (doc?.graph.nodes.find((n) => n.kind === 'loss')
    ? [(doc.graph.nodes.find((n) => n.kind === 'loss') as { predId: string }).predId]
    : []);

  const previewInputCols =
    datasetSamples.length > 0 ? Object.keys(datasetSamples[0].inputs) : [];
  const previewRows = datasetSamples.slice(0, 4);

  const wireSourceNode =
    selectedWire && doc ? doc.graph.nodes.find((n) => n.id === selectedWire.sourceId) ?? null : null;
  const wireTargetNode =
    selectedWire && doc ? doc.graph.nodes.find((n) => n.id === selectedWire.targetId) ?? null : null;

  return (
    <aside className="right-pane" aria-label="Stage view, step inspector, and query bar">
      {/* Section 1: Stage View (driven by `view ...` directive) */}
      <section className="right-section">
        <div className="section-header">
          <h2 className="section-title">Stage View</h2>
          <span id="stage-view-tag" className="section-tag">
            {doc?.view ?? '—'}
          </span>
        </div>
        <div className="section-body">
          <div className="stage-placeholder">
            <div className="stage-meta-row">
              <span className="stage-meta-label">Dataset</span>
              <span className="mono">{doc?.dataset ?? 'none'} ({datasetSamples.length} pts)</span>
            </div>
            <div className="stage-meta-row">
              <span className="stage-meta-label">Optimizer</span>
              <span className="mono">
                {doc ? `${doc.optimizer.kind}(lr=${formatNumber(doc.optimizer.lr, 3)})` : '—'}
              </span>
            </div>
            {previewRows.length > 0 && (
              <table className="stage-sample-table">
                <thead>
                  <tr>
                    {previewInputCols.map((col) => (
                      <th key={col}>{col}</th>
                    ))}
                    <th>target</th>
                  </tr>
                </thead>
                <tbody>
                  {previewRows.map((row, idx) => (
                    <tr key={idx}>
                      {previewInputCols.map((col) => {
                        const raw = row.inputs[col];
                        const val = typeof raw === 'number' ? formatNumber(raw, 2) : 'vec';
                        return <td key={col}>{val}</td>;
                      })}
                      <td>
                        {typeof row.target === 'number' ? formatNumber(row.target, 2) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            <p className="stage-caption">
              Interactive <span className="mono">{doc?.view ?? 'stage'}</span> canvas plots arrive
              in Milestone 5.
            </p>
          </div>
        </div>
      </section>

      {/* Section 2: Step Math Inspector */}
      <section className="right-section inspector-section">
        <div className="section-header">
          <h2 className="section-title">Step Math Inspector</h2>
          {node && <span className="section-tag">{node.id}</span>}
          {!node && selectedWire && <span className="section-tag">wire</span>}
        </div>
        <div className="section-body">
          <div className="inspector-card">
            {lastTrace && (
              <div
                className={`trace-banner${lastTrace.phase === 'backward' ? ' backward' : ''}${
                  lastTrace.hasNaN ? ' nan' : ''
                }`}
              >
                <div className="trace-phase">
                  Last Micro-Step · {lastTrace.phase} · {lastTrace.nodeId}
                </div>
                <div className="mono">{lastTrace.formulaSubstituted}</div>
                <div className="mono" style={{ marginTop: 2, color: 'var(--text-secondary)' }}>
                  out = {lastTrace.outputSummary}
                  {lastTrace.gradSummary ? ` · ${lastTrace.gradSummary}` : ''}
                </div>
              </div>
            )}

            {selectedWire && wireSourceNode && wireTargetNode ? (
              <>
                <div className="inspector-head">
                  <span className="inspector-id">
                    {selectedWire.sourceId} → {selectedWire.targetId}
                  </span>
                  <span className="inspector-kind">wire</span>
                </div>
                <div className="kv-grid">
                  <div className="kv-box">
                    <div className="kv-label">Signal Value</div>
                    <div
                      className={`kv-value${
                        wireSourceNode.output.data[0] > 0.005
                          ? ' pos'
                          : wireSourceNode.output.data[0] < -0.005
                            ? ' neg'
                            : ''
                      }`}
                    >
                      {formatTensorSummary(wireSourceNode.output, 4)}
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">Target Port</div>
                    <div className="kv-value">#{selectedWire.targetPortIndex}</div>
                  </div>
                </div>
                {wireTargetNode.kind === 'neuron' &&
                  wireTargetNode.inputs[selectedWire.targetPortIndex] && (
                    <div className="field-row">
                      <label htmlFor="inspector-wire-weight">
                        Weight ({selectedWire.sourceId}→{selectedWire.targetId})
                      </label>
                      <BufferedNumericInput
                        id="inspector-wire-weight"
                        ariaLabel="Selected wire weight"
                        value={wireTargetNode.inputs[selectedWire.targetPortIndex].weight.data[0]}
                        onCommit={(v) =>
                          onChangeNeuronWeight(
                            wireTargetNode.id,
                            selectedWire.targetPortIndex,
                            v,
                          )
                        }
                      />
                    </div>
                  )}
                <button
                  id="inspector-delete-wire-btn"
                  type="button"
                  className="tool-btn danger"
                  onClick={onDeleteSelectedWire}
                >
                  Delete Wire
                </button>
              </>
            ) : node ? (
              <>
                <div className="inspector-head">
                  <span className="inspector-id">{node.id}</span>
                  <span className="inspector-kind">
                    {node.kind === 'neuron'
                      ? node.activation
                      : node.kind === 'op'
                        ? node.op
                        : node.kind === 'loss'
                          ? node.lossKind
                          : node.kind}
                  </span>
                </div>

                <div className="kv-grid">
                  <div className="kv-box">
                    <div className="kv-label">Output</div>
                    <div
                      className={`kv-value${
                        node.output.data[0] > 0.005
                          ? ' pos'
                          : node.output.data[0] < -0.005
                            ? ' neg'
                            : ''
                      }`}
                    >
                      {formatTensorSummary(node.output, 4)}
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">Grad (dL/dout)</div>
                    <div className="kv-value">{formatNumber(node.output.grad[0], 4)}</div>
                  </div>
                </div>

                {node.kind === 'input' && (
                  <div className="field-list">
                    <div className="field-row">
                      <label htmlFor={`input-val-${node.id}`}>Value ({node.id})</label>
                      <BufferedNumericInput
                        id={`input-val-${node.id}`}
                        ariaLabel={`Input ${node.id} value`}
                        value={inputValues[node.id] ?? node.output.data[0]}
                        onCommit={(v) => onChangeInputValue(node.id, v)}
                      />
                    </div>
                    <div className="quick-btn-row">
                      {[0, 1, -1, 0.5].map((presetVal) => (
                        <button
                          key={presetVal}
                          type="button"
                          className="mini-btn"
                          onClick={() => onChangeInputValue(node.id, presetVal)}
                        >
                          {presetVal}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {node.kind === 'const' && (
                  <div className="field-row">
                    <label htmlFor={`const-val-${node.id}`}>Constant value</label>
                    <BufferedNumericInput
                      id={`const-val-${node.id}`}
                      ariaLabel={`Constant ${node.id} value`}
                      value={node.output.data[0]}
                      onCommit={(v) => onChangeConstValue(node.id, v)}
                    />
                  </div>
                )}

                {node.kind === 'neuron' && (
                  <>
                    <div className="equation-box">
                      <div className="equation-label">Equation (pre-act z = {formatNumber(node.preActivation, 4)})</div>
                      {`${node.id} = ${node.activation}(${node.inputs
                        .map((inp) => `${formatNumber(inp.weight.data[0], 2)}*${inp.sourceId}`)
                        .join(' + ')} + ${formatNumber(node.bias.data[0], 2)})`}
                    </div>

                    <div className="field-list">
                      {node.inputs.map((inp, idx) => (
                        <div className="field-row" key={`${inp.sourceId}-${idx}`}>
                          <label htmlFor={`w-${node.id}-${idx}`}>
                            w({inp.sourceId})
                          </label>
                          <BufferedNumericInput
                            id={`w-${node.id}-${idx}`}
                            ariaLabel={`Weight from ${inp.sourceId} to ${node.id}`}
                            value={inp.weight.data[0]}
                            onCommit={(v) => onChangeNeuronWeight(node.id, idx, v)}
                          />
                        </div>
                      ))}
                      <div className="field-row">
                        <label htmlFor={`bias-${node.id}`}>bias</label>
                        <BufferedNumericInput
                          id={`bias-${node.id}`}
                          ariaLabel={`Bias for ${node.id}`}
                          value={node.bias.data[0]}
                          onCommit={(v) => onChangeNeuronBias(node.id, v)}
                        />
                      </div>
                      <label className="toggle-row">
                        <input
                          id={`frozen-${node.id}`}
                          type="checkbox"
                          checked={Boolean(node.frozen)}
                          onChange={(e) => onToggleNodeFrozen(node.id, e.target.checked)}
                        />
                        Freeze weights &amp; bias during training
                      </label>
                    </div>
                  </>
                )}

                {node.kind === 'op' && (
                  <div className="equation-box">
                    <div className="equation-label">Operation</div>
                    {`${node.id} = ${node.op}(${node.inputIds.join(', ')})`}
                  </div>
                )}

                {node.kind === 'loss' && (
                  <div className="equation-box">
                    <div className="equation-label">Loss Objective</div>
                    {`${node.lossKind}(${node.predId}, ${
                      node.targetId ?? formatNumber(node.target.data[0], 2)
                    })`}
                  </div>
                )}

                <button
                  id="inspector-delete-node-btn"
                  type="button"
                  className="tool-btn danger"
                  onClick={onDeleteSelectedNode}
                >
                  Delete Node
                </button>
              </>
            ) : (
              <div className="inspector-empty">
                Select any node or wire on the schematic to inspect exact values, weights, and
                gradients.
                <br />
                <br />
                <strong>Poke [1]:</strong> click input pins to toggle live signals.
                <br />
                <strong>Edit [2]:</strong> drag nodes onto the grid, drag from an output pin to a
                node to connect a wire, or press <span className="mono">Delete</span> on any
                selection.
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Section 3: Query Agent I/O Bar */}
      <section className="right-section">
        <div className="section-header">
          <h2 className="section-title">Query Agent</h2>
          <span className="section-tag">
            {queryOutputIds.length > 0 ? `→ ${queryOutputIds.join(', ')}` : 'I/O'}
          </span>
        </div>
        <div className="query-bar">
          <div className="query-inputs-row">
            {queryInputIds.map((inId) => (
              <div className="query-field" key={inId}>
                <label htmlFor={`query-in-${inId}`}>{inId}</label>
                <input
                  id={`query-in-${inId}`}
                  type="number"
                  step="0.1"
                  className="num-input"
                  value={queryInputs[inId] ?? String(inputValues[inId] ?? 0)}
                  onChange={(e) => onChangeQueryInput(inId, e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') onRunQuery();
                  }}
                />
              </div>
            ))}
            <button
              id="query-run-btn"
              type="button"
              className="tool-btn primary"
              onClick={onRunQuery}
              disabled={!doc || queryOutputIds.length === 0}
            >
              Run
            </button>
          </div>
          <div className="query-output-row">
            <span style={{ color: 'var(--text-muted)' }}>
              {queryOutputIds[0] ?? 'out'}
            </span>
            <span id="query-output-value" style={{ fontWeight: 700 }}>
              {queryResult ?? '—'}
            </span>
          </div>
        </div>
      </section>
    </aside>
  );
}
