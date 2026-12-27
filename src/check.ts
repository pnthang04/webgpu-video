import espcnFixture from '../tests/fixtures/espcn-x3.json';
import spanFixture from '../tests/fixtures/spanv2-x4.json';
import spanHFixture from '../tests/fixtures/spanv2h-x4.json';
import { maxDifference, pixelShuffle } from './engine/cpu';
import { inputChannels, type Model } from './engine/model';
import type { Gpu, Upscaler } from './engine/upscaler';
import { groupsOf4 } from './engine/weights';

/** A small random image and what ONNX Runtime makes of it on the CPU. */
export function fixtureFor(model: Model) {
  const fixture = {
    'ESPCN x3': { ...espcnFixture, margin: 0 },
    'SPANV2 x4': spanFixture,
    'SPANV2-H x4': spanHFixture,
  }[model.name];
  if (!fixture) throw new Error(`No reference output for ${model.name}`);
  return fixture;
}

/** Compare an enlarged image, stored as [y][x][color], with ONNX Runtime. */
export function errorOf(image: ArrayLike<number>, model: Model): number {
  const { width, margin, output } = fixtureFor(model);
  return maxDifference(image, output, width * model.scale, inputChannels(model), margin * model.scale);
}

/** Largest difference from ONNX Runtime, for values from 0 to 1. */
export async function checkError(upscaler: Upscaler, model: Model): Promise<number> {
  const { width, height, input } = fixtureFor(model);
  const colors = inputChannels(model);
  const { scale } = model;
  upscaler.resize(width, height);
  upscaler.runModel(Float32Array.from(input));
  const stride = groupsOf4(scale * scale * colors) * 4;
  const image = pixelShuffle(await upscaler.readFeatures(), width, height, scale, colors, stride);
  return errorOf(image, model);
}

/**
 * Largest difference between recomputing only what changed and recomputing everything. It must be 0.
 * The size is not a multiple of a cell, and the changes sit in corners, at edges and in the middle.
 */
export async function checkSparse({ device }: Gpu, upscaler: Upscaler): Promise<{ error: number; recomputed: number }> {
  const [width, height] = [230, 150];
  let state = 1;
  const random = () => (state = (state * 48271) % 2147483647) & 255;
  const image = Uint8Array.from({ length: width * height * 4 }, random);
  const texture = device.createTexture({
    size: [width, height],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const show = (runModel: boolean, ...changes: [x: number, y: number, size: number][]) => {
    for (const [left, top, size] of changes) {
      for (let y = top; y < top + size; y++) {
        for (let x = left; x < left + size; x++) image[(y * width + x) * 4 + (random() % 3)] ^= 1 + (random() & 127);
      }
    }
    device.queue.writeTexture({ texture }, image, { bytesPerRow: width * 4 }, [width, height]);
    upscaler.process(texture, { runModel, measure: true });
  };
  let [error, recomputed] = [0, 0];
  const compare = async () => {
    await upscaler.readTimings();
    recomputed = Math.max(recomputed, upscaler.recomputed);
    const sparse = await upscaler.readFeatures();
    upscaler.repeatModel();
    const full = await upscaler.readFeatures();
    full.forEach((value, i) => (error = Math.max(error, Math.abs(value - sparse[i]))));
  };
  upscaler.resize(16, 16); // Forget what the buffers held before.
  upscaler.resize(width, height);
  show(true);
  await upscaler.readTimings();
  for (const change of [
    [120, 70, 1],
    [0, 0, 3],
    [width - 1, height - 1, 1],
    [127, 79, 2], // Across the border between cells.
  ] as [number, number, number][]) {
    show(true, change);
    await compare();
  }
  // Changes in frames that skip the model must not get lost.
  show(false, [40, 120, 2]);
  show(false, [200, 10, 2]);
  show(true);
  await compare();
  texture.destroy();
  return { error, recomputed };
}
