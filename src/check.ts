import espcnFixture from '../tests/fixtures/espcn-x3.json';
import spanFixture from '../tests/fixtures/spanv2-x4.json';
import spanHFixture from '../tests/fixtures/spanv2h-x4.json';
import { maxDifference, pixelShuffle } from './engine/cpu';
import { inputChannels, type Model } from './engine/model';
import type { Upscaler } from './engine/upscaler';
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
