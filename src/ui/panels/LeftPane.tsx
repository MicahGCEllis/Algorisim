import { useRef, useState } from 'react';
import { type AlgoParseError } from '../../algo/parser';
import { type ActivationKind, type AtomicOpKind } from '../../engine/ops';

export type LeftTab = 'blocks' | 'code';

export type PaletteBlockSpec =
  | { kind: 'input'; label: string; glyph: string; desc: string }
  | { kind: 'const'; label: string; glyph: string; desc: string }
  | { kind: 'neuron'; activation: ActivationKind; label: string; glyph: string; desc: string }
  | { kind: 'op'; op: AtomicOpKind; label: string; glyph: string; desc: string };

const IO_BLOCKS: readonly PaletteBlockSpec[] = [
  { kind: 'input', label: 'Input Pin', glyph: 'IN', desc: 'Scalar input source' },
  { kind: 'const', label: 'Constant', glyph: 'C', desc: 'Fixed scalar literal' },
];

const NEURON_BLOCKS: readonly PaletteBlockSpec[] = [
  { kind: 'neuron', activation: 'linear', label: 'Linear', glyph: 'Σ', desc: 'y = w·x + b' },
  { kind: 'neuron', activation: 'relu', label: 'ReLU', glyph: '⌈0', desc: 'max(0, w·x + b)' },
  { kind: 'neuron', activation: 'sigmoid', label: 'Sigmoid', glyph: 'σ', desc: '1 / (1 + e^-z)' },
  { kind: 'neuron', activation: 'tanh', label: 'Tanh', glyph: 'th', desc: 'tanh(w·x + b)' },
  { kind: 'neuron', activation: 'gelu', label: 'GELU', glyph: 'G', desc: 'Smooth Gaussian' },
];

const OP_BLOCKS: readonly PaletteBlockSpec[] = [
  { kind: 'op', op: 'add', label: 'Add', glyph: '+', desc: 'a + b' },
  { kind: 'op', op: 'sub', label: 'Subtract', glyph: '−', desc: 'a - b' },
  { kind: 'op', op: 'mul', label: 'Multiply', glyph: '×', desc: 'a * b' },
  { kind: 'op', op: 'div', label: 'Divide', glyph: '÷', desc: 'a / b' },
  { kind: 'op', op: 'square', label: 'Square', glyph: 'x²', desc: 'x * x' },
  { kind: 'op', op: 'sqrt', label: 'Sqrt', glyph: '√', desc: 'sqrt(x)' },
];

export interface LeftPaneProps {
  activeTab: LeftTab;
  onChangeTab: (tab: LeftTab) => void;
  algoText: string;
  onChangeAlgoText: (nextText: string) => void;
  parseErrors: readonly AlgoParseError[];
  onAddBlock: (spec: PaletteBlockSpec) => void;
  onFormatAlgo: () => void;
  onAutoLayout: () => void;
}

export default function LeftPane({
  activeTab,
  onChangeTab,
  algoText,
  onChangeAlgoText,
  parseErrors,
  onAddBlock,
  onFormatAlgo,
  onAutoLayout,
}: LeftPaneProps) {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const gutterRef = useRef<HTMLDivElement | null>(null);
  const hlRef = useRef<HTMLDivElement | null>(null);
  const [copied, setCopied] = useState(false);

  const lines = algoText.split(/\r?\n/);
  const errorLineSet = new Set<number>();
  for (const err of parseErrors) {
    errorLineSet.add(err.line);
  }

  const syncScroll = () => {
    const el = textareaRef.current;
    if (!el) return;
    if (gutterRef.current) gutterRef.current.scrollTop = el.scrollTop;
    if (hlRef.current) hlRef.current.scrollTop = el.scrollTop;
  };

  const jumpToError = (err: AlgoParseError) => {
    const el = textareaRef.current;
    if (!el) return;
    const textLines = algoText.split(/\r?\n/);
    let offset = 0;
    for (let i = 0; i < Math.min(err.line - 1, textLines.length); i++) {
      offset += textLines[i].length + 1;
    }
    const colOffset = Math.max(0, err.column - 1);
    const pos = Math.min(algoText.length, offset + colOffset);
    el.focus();
    el.setSelectionRange(pos, pos);
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(algoText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1200);
    } catch {
      // Clipboard may be unavailable in restricted contexts; ignore silently.
    }
  };

  return (
    <aside className="left-pane" aria-label="Blocks and code editor">
      <div className="pane-tabs" role="tablist" aria-label="Left pane tabs">
        <button
          id="tab-blocks"
          type="button"
          role="tab"
          aria-selected={activeTab === 'blocks'}
          className={`pane-tab${activeTab === 'blocks' ? ' active' : ''}`}
          onClick={() => onChangeTab('blocks')}
        >
          Blocks
        </button>
        <button
          id="tab-code"
          type="button"
          role="tab"
          aria-selected={activeTab === 'code'}
          className={`pane-tab${activeTab === 'code' ? ' active' : ''}`}
          onClick={() => onChangeTab('code')}
        >
          Code / .algo
          {parseErrors.length > 0 && <span className="tab-dot" title="Syntax errors" />}
        </button>
      </div>

      {activeTab === 'blocks' ? (
        <div className="blocks-scroll" role="tabpanel" aria-labelledby="tab-blocks">
          <section>
            <h2 className="palette-section-title">Inputs &amp; Values</h2>
            <div className="palette-grid">
              {IO_BLOCKS.map((item) => (
                <button
                  key={item.label}
                  id={`block-add-${item.kind}`}
                  type="button"
                  className="palette-item"
                  onClick={() => onAddBlock(item)}
                  title={`Add ${item.label} block to schematic`}
                >
                  <div className="palette-item-top">
                    <span className="palette-name">{item.label}</span>
                    <span className="palette-glyph">{item.glyph}</span>
                  </div>
                  <span className="palette-desc">{item.desc}</span>
                </button>
              ))}
            </div>
          </section>

          <section>
            <h2 className="palette-section-title">Neurons (Glass-Box)</h2>
            <div className="palette-grid">
              {NEURON_BLOCKS.map((item) => (
                <button
                  key={item.label}
                  id={`block-add-neuron-${item.kind === 'neuron' ? item.activation : item.kind}`}
                  type="button"
                  className="palette-item"
                  onClick={() => onAddBlock(item)}
                  title={`Add ${item.label} neuron to schematic`}
                >
                  <div className="palette-item-top">
                    <span className="palette-name">{item.label}</span>
                    <span className="palette-glyph">{item.glyph}</span>
                  </div>
                  <span className="palette-desc">{item.desc}</span>
                </button>
              ))}
            </div>
          </section>

          <section>
            <h2 className="palette-section-title">Atomic Math Ops</h2>
            <div className="palette-grid">
              {OP_BLOCKS.map((item) => (
                <button
                  key={item.label}
                  id={`block-add-op-${item.kind === 'op' ? item.op : item.kind}`}
                  type="button"
                  className="palette-item"
                  onClick={() => onAddBlock(item)}
                  title={`Add ${item.label} op to schematic`}
                >
                  <div className="palette-item-top">
                    <span className="palette-name">{item.label}</span>
                    <span className="palette-glyph">{item.glyph}</span>
                  </div>
                  <span className="palette-desc">{item.desc}</span>
                </button>
              ))}
            </div>
          </section>

          <section>
            <h2 className="palette-section-title">Subcircuit Chips</h2>
            <div className="palette-note">
              Custom <span className="mono">def</span> subcircuit chips &amp; drill-down arrive in
              Milestone 6. Click any primitive above to insert it onto the schematic and sync the{' '}
              <span className="mono">.algo</span> file.
            </div>
          </section>
        </div>
      ) : (
        <div className="editor-container" role="tabpanel" aria-labelledby="tab-code">
          <div className="editor-toolbar">
            <span
              id="algo-parse-status"
              className={`editor-status${parseErrors.length > 0 ? ' error' : ''}`}
            >
              {parseErrors.length === 0
                ? 'Valid .algo'
                : `${parseErrors.length} error${parseErrors.length === 1 ? '' : 's'}`}
            </span>
            <div className="editor-actions">
              <button
                id="algo-layout-btn"
                type="button"
                className="mini-btn"
                onClick={onAutoLayout}
                title="Recompute topological left-to-right auto-layout"
              >
                Layout
              </button>
              <button
                id="algo-format-btn"
                type="button"
                className="mini-btn"
                onClick={onFormatAlgo}
                disabled={parseErrors.length > 0}
                title="Serialize current graph cleanly back to .algo"
              >
                Format
              </button>
              <button
                id="algo-copy-btn"
                type="button"
                className="mini-btn"
                onClick={handleCopy}
                title="Copy .algo source to clipboard"
              >
                {copied ? 'Copied' : 'Copy'}
              </button>
            </div>
          </div>

          <div className="editor-surface">
            <div className="editor-gutter" ref={gutterRef} aria-hidden="true">
              {lines.map((_, idx) => {
                const lineNum = idx + 1;
                return (
                  <div
                    key={lineNum}
                    className={`gutter-line${errorLineSet.has(lineNum) ? ' has-error' : ''}`}
                  >
                    {lineNum}
                  </div>
                );
              })}
            </div>
            <div className="editor-textarea-wrap">
              <div className="editor-highlights" ref={hlRef} aria-hidden="true">
                {lines.map((_, idx) => {
                  const lineNum = idx + 1;
                  return (
                    <div
                      key={lineNum}
                      className={`editor-hl-line${errorLineSet.has(lineNum) ? ' has-error' : ''}`}
                    />
                  );
                })}
              </div>
              <textarea
                id="algo-editor-textarea"
                ref={textareaRef}
                className="editor-textarea"
                value={algoText}
                onChange={(e) => onChangeAlgoText(e.target.value)}
                onScroll={syncScroll}
                spellCheck={false}
                autoComplete="off"
                autoCorrect="off"
                autoCapitalize="off"
                aria-label=".algo blueprint source editor"
              />
            </div>
          </div>

          {parseErrors.length > 0 && (
            <div className="editor-errors" role="alert" aria-live="polite">
              {parseErrors.map((err, i) => (
                <button
                  key={`${err.line}:${err.column}:${i}`}
                  type="button"
                  className="editor-error-item"
                  onClick={() => jumpToError(err)}
                >
                  <span className="editor-error-loc">
                    L{err.line}:C{err.column}
                  </span>
                  <span>{err.message}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </aside>
  );
}
