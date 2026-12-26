import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { upscaleOnCpu } from '../src/engine/cpu';
import type { Model } from '../src/engine/model';
import { fromHalf, groupsOf4, packBias, packWeights, toHalf } from '../src/engine/weights';
import fixture from './fixtures/espcn-x3.json';

const file = (name: string) => readFileSync(new URL(`../public/models/${name}`, import.meta.url));
const bytes = file('espcn-x3.bin');
const model: Model = {
  ...JSON.parse(file('espcn-x3.json').toString()),
  data: new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)),
};

describe('CPU reference', () => {
  it('matches ONNX Runtime', () => {
    const { width, height, input, output } = fixture;
    const actual = upscaleOnCpu(model, Float32Array.from(input), width, height);
    expect(actual.length).toBe(output.length);
    const worst = Math.max(...output.map((value, i) => Math.abs(value - actual[i])));
    expect(worst).toBeLessThan(1e-5);
  });
});

describe('packed weights', () => {
  it.each(model.layers.map((layer, i) => [i + 1, layer] as const))('keep every weight of conv %i', (_, layer) => {
    const { kernel, inChannels, outChannels, weightOffset } = layer;
    const packed = packWeights(layer, model.data);
    const columns = inChannels === 1 ? 1 : 4;
    const inGroups = inChannels === 1 ? 1 : groupsOf4(inChannels);
    const outGroups = groupsOf4(outChannels);
    // Walk the packed array in shader order and look each value up in the original layout.
    let at = 0;
    for (let ky = 0; ky < kernel; ky++)
      for (let kx = 0; kx < kernel; kx++)
        for (let ig = 0; ig < inGroups; ig++)
          for (let og = 0; og < outGroups; og++)
            for (let column = 0; column < columns; column++)
              for (let row = 0; row < 4; row++) {
                const i = ig * columns + column;
                const o = og * 4 + row;
                const source = weightOffset + ((o * inChannels + i) * kernel + ky) * kernel + kx;
                const expected = i < inChannels && o < outChannels ? model.data[source] : 0;
                if (packed[at++] !== expected) throw new Error(`Wrong weight at out ${o}, in ${i}, ${ky}, ${kx}`);
              }
    expect(at).toBe(packed.length);
  });

  it('pads the bias to a multiple of four', () => {
    const last = model.layers[model.layers.length - 1];
    expect(packBias(last, model.data)).toHaveLength(12);
  });
});

describe('half precision', () => {
  it.each([
    [0, 0x0000],
    [-0, 0x8000],
    [1, 0x3c00],
    [-2, 0xc000],
    [65504, 0x7bff],
    [65520, 0x7c00],
    [2 ** -24, 0x0001],
    [2 ** -14, 0x0400],
    [1 + 2 ** -11, 0x3c00],
    [1 + 3 * 2 ** -11, 0x3c02],
  ])('encodes %d', (value, bits) => expect(toHalf(value)).toBe(bits));

  it('restores every finite value', () => {
    for (let bits = 0; bits < 0x10000; bits++) {
      const value = fromHalf(bits);
      if (Number.isFinite(value) && toHalf(value) !== bits) throw new Error(`Failed for ${bits}`);
    }
  });
});
