import type { ConvLayer, Model } from './model';

/** Plain convolution on the CPU. Slow on purpose: it is the reference the shaders are checked against. */
function convolve(layer: ConvLayer, data: Float32Array, src: Float32Array, w: number, h: number): Float32Array {
  const { kernel, inChannels, outChannels, relu, weightOffset, biasOffset } = layer;
  const pad = kernel >> 1;
  const dst = new Float32Array(w * h * outChannels);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      for (let o = 0; o < outChannels; o++) {
        let sum = data[biasOffset + o];
        for (let i = 0; i < inChannels; i++) {
          for (let ky = 0; ky < kernel; ky++) {
            const sy = y + ky - pad;
            if (sy < 0 || sy >= h) continue;
            for (let kx = 0; kx < kernel; kx++) {
              const sx = x + kx - pad;
              if (sx < 0 || sx >= w) continue;
              const weight = data[weightOffset + ((o * inChannels + i) * kernel + ky) * kernel + kx];
              sum += weight * src[(sy * w + sx) * inChannels + i];
            }
          }
        }
        dst[(y * w + x) * outChannels + o] = relu ? Math.max(sum, 0) : sum;
      }
    }
  }
  return dst;
}

/** Turn scale² channels per pixel into a scale-times larger image. `stride` is the stored channel count. */
export function pixelShuffle(src: Float32Array, w: number, h: number, scale: number, stride = scale * scale) {
  const dst = new Float32Array(w * h * scale * scale);
  for (let y = 0; y < h * scale; y++) {
    for (let x = 0; x < w * scale; x++) {
      const channel = (y % scale) * scale + (x % scale);
      const pixel = Math.floor(y / scale) * w + Math.floor(x / scale);
      dst[y * w * scale + x] = src[pixel * stride + channel];
    }
  }
  return dst;
}

export function upscaleOnCpu(model: Model, luma: Float32Array, w: number, h: number): Float32Array {
  let features = luma;
  for (const layer of model.layers) features = convolve(layer, model.data, features, w, h);
  return pixelShuffle(features, w, h, model.scale);
}
