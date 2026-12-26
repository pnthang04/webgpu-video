import type { Variant } from './engine/shaders';

export const VARIANT_LABELS: Record<Variant, string> = {
  naive: 'Cơ bản, từng số một',
  packed: 'Gộp 4 kênh, 32-bit',
  'packed-f16': 'Gộp 4 kênh, 16-bit',
};
