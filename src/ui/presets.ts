import linearPreset from '../../presets/01_linear_regression.algo?raw';
import xorPreset from '../../presets/02_xor_mlp.algo?raw';

export interface BuiltInPreset {
  id: string;
  filename: string;
  label: string;
  source: string;
}

export const BUILT_IN_PRESETS: readonly BuiltInPreset[] = [
  {
    id: 'xor_mlp',
    filename: '02_xor_mlp.algo',
    label: '02 · XOR MLP',
    source: xorPreset,
  },
  {
    id: 'linear_regression',
    filename: '01_linear_regression.algo',
    label: '01 · Linear Regression',
    source: linearPreset,
  },
];

export const DEFAULT_PRESET_ID = 'xor_mlp';

export function getPresetById(id: string): BuiltInPreset {
  return BUILT_IN_PRESETS.find((p) => p.id === id) ?? BUILT_IN_PRESETS[0];
}
