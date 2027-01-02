import { BUILT_IN_PRESETS } from '../presets';

export type StudioTool = 'poke' | 'edit';
export type StudioTheme = 'light' | 'dark';

export interface TopBarProps {
  presetId: string;
  onSelectPreset: (id: string) => void;
  tool: StudioTool;
  onSelectTool: (tool: StudioTool) => void;
  isPlaying: boolean;
  onTogglePlay: () => void;
  onStepNode: () => void;
  onStepBack: () => void;
  canStepBack: boolean;
  onStepEpoch: () => void;
  onReset: () => void;
  canTrain: boolean;
  speed: number;
  onChangeSpeed: (speed: number) => void;
  epoch: number;
  loss: number | null;
  theme: StudioTheme;
  onToggleTheme: () => void;
}

export default function TopBar({
  presetId,
  onSelectPreset,
  tool,
  onSelectTool,
  isPlaying,
  onTogglePlay,
  onStepNode,
  onStepBack,
  canStepBack,
  onStepEpoch,
  onReset,
  canTrain,
  speed,
  onChangeSpeed,
  epoch,
  loss,
  theme,
  onToggleTheme,
}: TopBarProps) {
  const lossIsNaN = loss !== null && Number.isNaN(loss);
  const lossLabel =
    loss === null ? '—' : Number.isNaN(loss) ? 'NaN' : loss.toFixed(4);

  return (
    <header className="topbar" role="banner">
      <div className="topbar-group">
        <h1 className="topbar-brand">
          <span className="brand-mark" aria-hidden="true">
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
              <circle cx="3" cy="4.5" r="2" fill="currentColor" />
              <circle cx="3" cy="11.5" r="2" fill="currentColor" />
              <rect x="9.5" y="5" width="4.5" height="6" rx="1" stroke="currentColor" strokeWidth="1.6" />
              <path d="M5 4.5H7.2V7H9.5M5 11.5H7.2V9H9.5" stroke="currentColor" strokeWidth="1.4" />
            </svg>
          </span>
          Algorisim
        </h1>
        <select
          id="preset-select"
          className="preset-select"
          aria-label="Select preset blueprint"
          value={presetId}
          onChange={(e) => onSelectPreset(e.target.value)}
        >
          {BUILT_IN_PRESETS.map((preset) => (
            <option key={preset.id} value={preset.id}>
              {preset.label}
            </option>
          ))}
        </select>
        <div className="topbar-divider" />
        <div className="segmented" role="group" aria-label="Canvas tool">
          <button
            id="tool-poke-btn"
            type="button"
            className={`seg-btn${tool === 'poke' ? ' active' : ''}`}
            onClick={() => onSelectTool('poke')}
            aria-pressed={tool === 'poke'}
            title="Poke tool: click input pins to toggle values (Shortcut: 1)"
          >
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path
                d="M6 2.5V8.5M6 2.5C6 1.7 7.5 1.7 7.5 2.5V7M7.5 5.5C7.5 4.8 9.2 4.8 9.2 5.5V7.5M9.2 6C9.2 5.3 10.9 5.3 10.9 6V8.5M10.9 7C10.9 6.3 12.5 6.3 12.5 7V10C12.5 12.5 10.6 14 8.2 14C5.8 14 4.4 12.5 3.6 10.4L2.8 8.3C2.5 7.5 3.5 6.9 4.2 7.5L6 9.1"
                stroke="currentColor"
                strokeWidth="1.35"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            Poke
            <span className="kbd-hint">1</span>
          </button>
          <button
            id="tool-edit-btn"
            type="button"
            className={`seg-btn${tool === 'edit' ? ' active' : ''}`}
            onClick={() => onSelectTool('edit')}
            aria-pressed={tool === 'edit'}
            title="Edit tool: drag nodes, wire ports, delete selection (Shortcut: 2)"
          >
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path
                d="M3 2.5L12.5 7.5L8.2 8.7L6.7 13L3 2.5Z"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinejoin="round"
              />
            </svg>
            Edit
            <span className="kbd-hint">2</span>
          </button>
        </div>
      </div>

      <div className="topbar-group" role="group" aria-label="Simulation transport">
        <button
          id="transport-play-btn"
          type="button"
          className={`tool-btn${isPlaying ? ' primary' : ''}`}
          onClick={onTogglePlay}
          disabled={!canTrain}
          title={isPlaying ? 'Pause training loop' : 'Play continuous training epochs'}
        >
          {isPlaying ? (
            <>
              <svg width="10" height="10" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
                <rect x="2" y="1.5" width="3" height="9" rx="0.6" />
                <rect x="7" y="1.5" width="3" height="9" rx="0.6" />
              </svg>
              Pause
            </>
          ) : (
            <>
              <svg width="10" height="10" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
                <path d="M2.5 1.5L10.5 6L2.5 10.5V1.5Z" />
              </svg>
              Play
            </>
          )}
        </button>
        <button
          id="transport-step-node-btn"
          type="button"
          className="tool-btn"
          onClick={onStepNode}
          title="Execute next single node in forward/backward micro-step order"
        >
          Step Node
        </button>
        <button
          id="transport-step-back-btn"
          type="button"
          className="tool-btn"
          onClick={onStepBack}
          disabled={!canStepBack}
          title="Step back to previous micro-step trace"
        >
          Step Back
        </button>
        <button
          id="transport-step-epoch-btn"
          type="button"
          className="tool-btn"
          onClick={onStepEpoch}
          disabled={!canTrain}
          title="Train one full epoch over the active dataset"
        >
          Step Epoch
        </button>
        <button
          id="transport-reset-btn"
          type="button"
          className="tool-btn"
          onClick={onReset}
          title="Reset blueprint weights and micro-step cursor"
        >
          Reset
        </button>
        <label className="speed-control" htmlFor="speed-slider" title="Epochs per second">
          <span>Speed</span>
          <input
            id="speed-slider"
            type="range"
            min={1}
            max={20}
            step={1}
            value={speed}
            onChange={(e) => onChangeSpeed(Number(e.target.value))}
          />
          <span className="mono">{speed}x</span>
        </label>
      </div>

      <div className="topbar-group">
        <div className="readout-chip" aria-live="polite">
          <span className="readout-item">
            <span className="readout-label">Ep</span>
            <span id="readout-epoch" className="readout-value">
              {epoch}
            </span>
          </span>
          <span className="readout-item">
            <span className="readout-label">Loss</span>
            <span id="readout-loss" className={`readout-value${lossIsNaN ? ' nan' : ''}`}>
              {lossLabel}
            </span>
          </span>
        </div>
        <button
          id="theme-toggle-btn"
          type="button"
          className="tool-btn"
          onClick={onToggleTheme}
          title={`Switch to ${theme === 'light' ? 'Dark' : 'Logisim Light'} theme`}
          aria-label="Toggle color theme"
        >
          {theme === 'light' ? (
            <>
              <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path
                  d="M13.2 10.1A5.6 5.6 0 0 1 5.9 2.8a5.6 5.6 0 1 0 7.3 7.3Z"
                  stroke="currentColor"
                  strokeWidth="1.4"
                  strokeLinejoin="round"
                />
              </svg>
              Dark
            </>
          ) : (
            <>
              <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <circle cx="8" cy="8" r="3" stroke="currentColor" strokeWidth="1.4" />
                <path
                  d="M8 1.5V3M8 13V14.5M1.5 8H3M13 8H14.5M3.4 3.4L4.5 4.5M11.5 11.5L12.6 12.6M12.6 3.4L11.5 4.5M4.5 11.5L3.4 12.6"
                  stroke="currentColor"
                  strokeWidth="1.3"
                  strokeLinecap="round"
                />
              </svg>
              Light
            </>
          )}
        </button>
      </div>
    </header>
  );
}
