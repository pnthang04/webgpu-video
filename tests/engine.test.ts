import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { featuresOnCpu, maxDifference, pixelShuffle } from '../src/engine/cpu';
import type { Model } from '../src/engine/model';
import { shareBuffers } from '../src/engine/upscaler';
import { fromHalf, groupsOf4, packBias, packWeights, toHalf } from '../src/engine/weights';
import espcnFixture from './fixtures/espcn-x3.json';
import spanFixture from './fixtures/spanv2-x4.json';
import spanHFixture from './fixtures/spanv2h-x4.json';

const file = (name: string) => readFileSync(new URL(`../public/models/${name}`, import.meta.url));
const load = (name: string): Model => {
  const bytes = file(`${name}.bin`);
  const data = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  return { ...JSON.parse(file(`${name}.json`).toString()), data };
};
const model = load('espcn-x3');
const span = load('spanv2-x4');

describe('CPU reference', () => {
  it.each([
    ['ESPCN', model, { ...espcnFixture, margin: 0 }],
    ['SPANV2', span, spanFixture],
    ['SPANV2-H', load('spanv2h-x4'), spanHFixture],
  ])('matches ONNX Runtime on %s', (_, { scale, head, ...rest }, { width, height, margin, input, output }) => {
    const colors = head ? 3 : 1;
    const features = featuresOnCpu({ scale, head, ...rest }, Float32Array.from(input), width, height);
    const actual = pixelShuffle(features, width, height, scale, colors);
    expect(actual.length).toBe(output.length);
    expect(maxDifference(actual, output, width * scale, colors, margin * scale)).toBeLessThan(1e-5);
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
    for (let ig = 0; ig < inGroups; ig++)
      for (let ky = 0; ky < kernel; ky++)
        for (let kx = 0; kx < kernel; kx++)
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
    expect(packBias(last.biasOffset, last.outChannels, model.data)).toHaveLength(12);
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

describe('buffer sharing', () => {
  it.each([
    ['ESPCN', model, 4],
    ['SPANV2', span, 4],
  ])('never overwrites something %s still needs', (_, { layers, head }, most) => {
    const sizes = [...layers.map((l) => groupsOf4(l.outChannels)), ...(head ? [groupsOf4(head.outChannels)] : [])];
    const slots = shareBuffers({ layers }, sizes);
    expect(new Set(slots).size).toBeLessThanOrEqual(most);
    slots.forEach((slot, i) => {
      const reads = i ? [i - 1] : [];
      if (layers[i]?.attention) reads.push(layers[i].attention!.skip);
      for (const from of reads) {
        // From the moment it is written until it is read here, nobody else may use the buffer.
        expect(slots.slice(from + 1, i + 1)).not.toContain(slots[from]);
      }
      expect(sizes[slots.indexOf(slot)]).toBe(sizes[i]);
    });
  });
});
