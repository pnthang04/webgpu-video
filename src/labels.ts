import type { Kernel } from './engine/shaders';

/** The slow starting point. See `Kernel.naive`. */
export const NAIVE: Kernel = { naive: true, scalar: 'f32', workgroup: [8, 8], block: [1, 1] };

const base: Kernel = { scalar: 'f32', workgroup: [8, 8], block: [1, 1] };

/** What the demo uses: the fastest on every GPU tried so far. */
export const DEFAULT: Kernel = { ...base, block: [1, 2], planar: true, halfStorage: true, sparse: true };

/** Steps from simple to fast, all safe at video size, for the benchmark page. */
export const KERNELS: Record<string, Kernel> = {
  'Từng điểm ảnh': base,
  'Hai điểm ảnh': { ...base, block: [1, 2] },
  'Hai điểm ảnh, xếp theo kênh': { ...base, block: [1, 2], planar: true },
  'Hai điểm ảnh, xếp theo kênh, lưu 16-bit': DEFAULT,
};
