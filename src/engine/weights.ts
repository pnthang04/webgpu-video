import type { ConvLayer } from './model';

export const groupsOf4 = (channels: number) => Math.ceil(channels / 4);

/**
 * Reorder weights so the shader reads them front to back.
 *
 * Four input channels and four output channels form one mat4x4, whose column j holds the weights
 * from input channel j. Matrices are ordered [ky][kx][input group][output group]. A layer with a
 * single input channel stores one vec4 per output group instead.
 */
export function packWeights(layer: ConvLayer, data: Float32Array): Float32Array<ArrayBuffer> {
  const { kernel, inChannels, outChannels, weightOffset } = layer;
  const outGroups = groupsOf4(outChannels);
  const columns = inChannels === 1 ? 1 : 4;
  const inGroups = inChannels === 1 ? 1 : groupsOf4(inChannels);
  const packed = new Float32Array(kernel * kernel * inGroups * outGroups * columns * 4);
  for (let o = 0; o < outChannels; o++) {
    for (let i = 0; i < inChannels; i++) {
      for (let ky = 0; ky < kernel; ky++) {
        for (let kx = 0; kx < kernel; kx++) {
          const block = ((ky * kernel + kx) * inGroups + Math.floor(i / columns)) * outGroups + (o >> 2);
          packed[(block * columns + (i % columns)) * 4 + (o & 3)] =
            data[weightOffset + ((o * inChannels + i) * kernel + ky) * kernel + kx];
        }
      }
    }
  }
  return packed;
}

export function packBias(layer: ConvLayer, data: Float32Array): Float32Array<ArrayBuffer> {
  const packed = new Float32Array(groupsOf4(layer.outChannels) * 4);
  packed.set(data.subarray(layer.biasOffset, layer.biasOffset + layer.outChannels));
  return packed;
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
