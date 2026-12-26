import type { Kernel } from './engine/shaders';

const packed = (scalar: Kernel['scalar'], ...block: [number, number]): Kernel => ({ scalar, workgroup: [8, 8], block });

/** The slow starting point. See `Kernel.naive`. */
export const NAIVE: Kernel = { naive: true, scalar: 'f32', workgroup: [8, 8], block: [1, 1] };

/** Safe at video size. The page measures them and starts with the fastest. */
export const KERNELS: Record<string, Kernel> = {
  '1 điểm ảnh mỗi lượt': packed('f32', 1, 1),
  '2 điểm ảnh mỗi lượt': packed('f32', 2, 1),
  '4 điểm ảnh mỗi lượt': packed('f32', 2, 2),
};
