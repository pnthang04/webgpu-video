import type { ConvLayer, HeadLayer } from './model';

export const groupsOf4 = (channels: number) => Math.ceil(channels / 4);

type Shape = Pick<ConvLayer, 'kernel' | 'inChannels' | 'outChannels' | 'weightOffset'>;

/**
 * Reorder weights so the shader reads them front to back.
 *
 * Four input channels and four output channels form one mat4x4, whose column j holds the weights
 * from input channel j. Matrices are ordered [input group][ky][kx][output group]. A layer with a
 * single input channel stores one vec4 per output group instead.
 */
export function packWeights(layer: Shape, data: Float32Array): Float32Array<ArrayBuffer> {
  const { kernel, inChannels, outChannels, weightOffset } = layer;
  const outGroups = groupsOf4(outChannels);
  const columns = inChannels === 1 ? 1 : 4;
  const taps = kernel * kernel;
  const packed = new Float32Array(taps * Math.ceil(inChannels / columns) * outGroups * columns * 4);
  for (let o = 0; o < outChannels; o++) {
    for (let i = 0; i < inChannels; i++) {
      for (let tap = 0; tap < taps; tap++) {
        const block = (Math.floor(i / columns) * taps + tap) * outGroups + (o >> 2);
        packed[(block * columns + (i % columns)) * 4 + (o & 3)] = data[weightOffset + (o * inChannels + i) * taps + tap];
      }
    }
  }
  return packed;
}

const WINOGRAD = [
  [1, 0, 0],
  [0.5, 0.5, 0.5],
  [0.5, -0.5, 0.5],
  [0, 0, 1],
];

/** 3x3 weights turned into the 16 products of Winograd F(2x2, 3x3), as [product][input group][output group]. */
export function packWinograd(layer: Shape, data: Float32Array): Float32Array<ArrayBuffer> {
  const { inChannels, outChannels, weightOffset } = layer;
  const [inGroups, outGroups] = [groupsOf4(inChannels), groupsOf4(outChannels)];
  const packed = new Float32Array(16 * inGroups * outGroups * 16);
  for (let o = 0; o < outChannels; o++) {
    for (let i = 0; i < inChannels; i++) {
      const at = weightOffset + (o * inChannels + i) * 9;
      for (let part = 0; part < 16; part++) {
        const [row, column] = [WINOGRAD[part >> 2], WINOGRAD[part & 3]];
        let sum = 0;
        for (let k = 0; k < 9; k++) sum += row[Math.floor(k / 3)] * column[k % 3] * data[at + k];
        packed[(((part * inGroups + (i >> 2)) * outGroups + (o >> 2)) * 4 + (i & 3)) * 4 + (o & 3)] = sum;
      }
    }
  }
  return packed;
}

/** Pad to a multiple of 4 values, so the shader can read vec4s. */
export function packBias(offset: number, channels: number, data: Float32Array): Float32Array<ArrayBuffer> {
  const packed = new Float32Array(groupsOf4(channels) * 4);
  packed.set(data.subarray(offset, offset + channels));
  return packed;
}

/** The three weight buffers of `headShader`, in binding order. */
export function packHead(head: HeadLayer, data: Float32Array): Float32Array<ArrayBuffer>[] {
  const { inChannels, outChannels, pixelWeightOffset, depthWeightOffset, pointWeightOffset } = head;
  const stride = groupsOf4(inChannels) * 4;
  const depth = new Float32Array(9 * stride);
  for (let i = 0; i < inChannels; i++) {
    for (let tap = 0; tap < 9; tap++) depth[tap * stride + i] = data[depthWeightOffset + i * 9 + tap];
  }
  return [
    packWeights({ kernel: 5, inChannels: 3, outChannels, weightOffset: pixelWeightOffset }, data),
    depth,
    packWeights({ kernel: 1, inChannels, outChannels, weightOffset: pointWeightOffset }, data),
  ];
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** Convert to IEEE half precision, rounding to nearest even. */
export function toHalf(value: number): number {
  f32[0] = value;
  const bits = u32[0];
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  const mantissa = bits & 0x7fffff;
  if (exponent === 0xff) return sign | 0x7c00 | (mantissa ? 0x200 : 0);
  const e = exponent - 112;
  if (e >= 31) return sign | 0x7c00;
  if (e < -10) return sign;
  const full = e <= 0 ? mantissa | 0x800000 : (e << 23) | mantissa;
  const shift = e <= 0 ? 14 - e : 13;
  const half = full >>> shift;
  const rest = full & ((1 << shift) - 1);
  const middle = 1 << (shift - 1);
  return sign | (half + (rest > middle || (rest === middle && half & 1) ? 1 : 0));
}

export const toHalfArray = (values: Float32Array): Uint16Array<ArrayBuffer> => Uint16Array.from(values, toHalf);

export function fromHalf(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
}
