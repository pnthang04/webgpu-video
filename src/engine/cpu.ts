import type { ConvLayer, HeadLayer, Model } from './model';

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

/**
 * Turn scale² channels per pixel and color into a scale-times larger image, stored as [y][x][color].
 * `stride` is the stored channel count.
 */
export function pixelShuffle(src: Float32Array, w: number, h: number, scale: number, colors = 1, stride?: number) {
  const channels = stride ?? scale * scale * colors;
  const dst = new Float32Array(w * h * scale * scale * colors);
  for (let y = 0; y < h * scale; y++) {
    for (let x = 0; x < w * scale; x++) {
      const pixel = Math.floor(y / scale) * w + Math.floor(x / scale);
      const sub = (y % scale) * scale + (x % scale);
      for (let c = 0; c < colors; c++) {
        dst[(y * w * scale + x) * colors + c] = src[pixel * channels + c * scale * scale + sub];
      }
    }
  }
  return dst;
}

/** Largest difference between two [y][x][color] images, ignoring `margin` pixels on every side. */
export function maxDifference(a: ArrayLike<number>, b: ArrayLike<number>, width: number, colors = 1, margin = 0) {
  const height = a.length / width / colors;
  let worst = 0;
  for (let y = margin; y < height - margin; y++) {
    for (let at = (y * width + margin) * colors; at < ((y + 1) * width - margin) * colors; at++) {
      worst = Math.max(worst, Math.abs(a[at] - b[at]));
    }
  }
  return worst;
}

/** (f + x) * (weights · f + bias) for every pixel. */
function attend(layer: ConvLayer, data: Float32Array, f: Float32Array, x: Float32Array): Float32Array {
  const { weightOffset, biasOffset } = layer.attention!;
  const channels = layer.outChannels;
  return f.map((value, at) => {
    const o = at % channels;
    let guide = data[biasOffset + o];
    for (let i = 0; i < channels; i++) guide += data[weightOffset + o * channels + i] * f[at - o + i];
    return (value + x[at]) * guide;
  });
}

function runHead(head: HeadLayer, data: Float32Array, input: Float32Array, src: Float32Array, w: number, h: number) {
  const { inChannels, outChannels, pixelWeightOffset, depthWeightOffset, pointWeightOffset } = head;
  const conv = { relu: false, biasOffset: data.length };
  const padded = new Float32Array(data.length + Math.max(inChannels, outChannels));
  padded.set(data);
  const pixel = { ...conv, kernel: 5, inChannels: 3, outChannels, weightOffset: pixelWeightOffset };
  const point = { ...conv, kernel: 1, inChannels, outChannels, weightOffset: pointWeightOffset };
  const filtered = src.map((_, at) => {
    const i = at % inChannels;
    const p = (at - i) / inChannels;
    let sum = 0;
    for (let k = 0; k < 9; k++) {
      const sx = (p % w) + (k % 3) - 1;
      const sy = Math.floor(p / w) + Math.floor(k / 3) - 1;
      if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
      sum += data[depthWeightOffset + i * 9 + k] * src[(sy * w + sx) * inChannels + i];
    }
    return sum;
  });
  const colors = convolve(pixel, padded, input, w, h);
  return convolve(point, padded, filtered, w, h).map((value, i) => value + colors[i]);
}

/** Raw model output as [y][x][channel], before the pixel shuffle. */
export function featuresOnCpu(model: Model, input: Float32Array, w: number, h: number): Float32Array {
  const outputs: Float32Array[] = [];
  for (const layer of model.layers) {
    const f = convolve(layer, model.data, outputs[outputs.length - 1] ?? input, w, h);
    outputs.push(layer.attention ? attend(layer, model.data, f, outputs[layer.attention.skip]) : f);
  }
  const last = outputs[outputs.length - 1];
  return model.head ? runHead(model.head, model.data, input, last, w, h) : last;
}
