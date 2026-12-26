import type { ConvLayer, HeadLayer } from './model';
import { groupsOf4 } from './weights';

/** How the shaders are written. The results are the same; which one is fastest depends on the GPU. */
export interface Kernel {
  /**
   * One number at a time: the starting point the others are compared with. Only for tiny inputs. At
   * 640x360 it kept an RX 5500M busy so long that Windows reset the GPU.
   */
  naive?: boolean;
  scalar: 'f32' | 'f16';
  workgroup: [number, number];
  /** Pixels computed together by one shader invocation. Neighbours share most of what they read. */
  block: [number, number];
  /** Groups of 4 output channels computed together. Left out: all of them. */
  outGroups?: number;
  /** Use Winograd's algorithm where possible. `block` then counts tiles of 2x2 pixels. */
  winograd?: boolean;
}

/**
 * Every image buffer has this many empty pixels on each side. They stay zero, which is the padding
 * the models expect, so the shaders never have to check for the image border when reading.
 */
export const PAD = 2;

const header = (kernel: Kernel) => (kernel.scalar === 'f16' ? 'enable f16;\n' : '');
const range = (count: number) => Array.from({ length: count }, (_, i) => i);
const lines = <T>(items: T[], line: (item: T) => string) => items.map(line).join('\n');

const LUMA = 'const LUMA = vec3f(0.299, 0.587, 0.114);';
const INDEX = `fn index(p: vec2i) -> i32 { return (p.y + ${PAD}) * (size.x + ${2 * PAD}) + p.x + ${PAD}; }`;

/** Dispatch size for a pass that covers the whole image. */
export function workgroups(kernel: Kernel, width: number, height: number, outGroups = 1): [number, number, number] {
  const { workgroup, block } = kernel;
  return [
    Math.ceil(width / (workgroup[0] * block[0])),
    Math.ceil(height / (workgroup[1] * block[1])),
    Math.ceil(outGroups / (kernel.outGroups ?? outGroups)),
  ];
}

/** Features are stored as [y][x][channel], with channels padded to a multiple of 4. */
export function convShader(layer: ConvLayer, kernel: Kernel): string {
  if (kernel.naive) return naiveConv(layer);
  return usesWinograd(layer, kernel) ? winogradConv(layer, kernel) : packedConv(layer, kernel);
}

export const usesWinograd = ({ kernel, outChannels }: ConvLayer, tuning: Kernel) =>
  Boolean(tuning.winograd) && kernel === 3 && groupsOf4(outChannels) % 4 === 0;

/**
 * Winograd F(2x2, 3x3): a 2x2 tile of output needs 16 products per channel pair instead of 36.
 *
 * Invocation x of a workgroup handles one of the 16 products for `block[0]` neighbouring tiles.
 * Each needs only 4 input pixels, added or subtracted. The products go to workgroup memory, and
 * after a barrier the same invocations combine them into output pixels.
 */
function winogradConv({ inChannels, outChannels, relu, attention }: ConvLayer, tuning: Kernel): string {
  const S = tuning.scalar;
  const V = `vec4<${S}>`;
  const inGroups = groupsOf4(inChannels);
  const outGroups = groupsOf4(outChannels);
  const tiles = range(tuning.block[0]);
  const rows = tuning.workgroup[1];
  const groups = range(outGroups);
  const own = range(outGroups / 4);
  const perTile = 16 * outGroups;
  const product = (tile: string, y: number, x: number, g: string) =>
    `products[(${tile}) * ${perTile} + ${(y * 4 + x) * outGroups} + ${g}]`;
  // Output pixel 0 adds products 0, 1, 2 of its row or column; pixel 1 is product 1 - 2 - 3.
  const combine = (tile: string, g: string) => {
    const row = (y: number) =>
      `select(${product(tile, y, 0, g)} + ${product(tile, y, 1, g)} + ${product(tile, y, 2, g)}, ` +
      `${product(tile, y, 1, g)} - ${product(tile, y, 2, g)} - ${product(tile, y, 3, g)}, right)`;
    return `select(${row(0)} + ${row(1)} + ${row(2)}, ${row(1)} - ${row(2)} - ${row(3)}, low)`;
  };
  return /* wgsl */ `${header(tuning)}
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var<storage, read> src: array<${V}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${V}>;
@group(0) @binding(3) var<storage, read> weights: array<mat4x4<${S}>>;
@group(0) @binding(4) var<storage, read> bias: array<${V}>;
${
  attention
    ? `@group(0) @binding(5) var<storage, read> skip: array<${V}>;
@group(0) @binding(6) var<storage, read> guide: array<mat4x4<${S}>>;
@group(0) @binding(7) var<storage, read> guide_bias: array<${V}>;
var<workgroup> sums: array<${V}, ${tiles.length * rows * 4 * outGroups}>;`
    : ''
}
var<workgroup> products: array<${V}, ${tiles.length * rows * perTile}>;
${INDEX}

// The two input positions each product reads along one axis, and the sign of the second.
const FIRST = array(0, 1, 2, 1);
const SECOND = array(2, 2, 1, 3);
const SIGN = array<${S}, 4>(-1, 1, -1, -1);

@compute @workgroup_size(16, ${rows})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let corner = vec2i(group.xy) * vec2i(${2 * tiles.length}, ${2 * rows}) + vec2i(0, 2 * i32(local.y));
  let part = i32(local.x);
  let fx = part % 4;
  let fy = part / 4;
  let x0 = FIRST[fx];
  let x1 = SECOND[fx];
  let y0 = FIRST[fy];
  let y1 = SECOND[fy];
  let sx = SIGN[fx];
  let sy = SIGN[fy];
  let row = i32(local.y) * ${tiles.length};
${lines(tiles, (t) => `  let o${t} = corner + vec2i(${2 * t - 1}, -1);
  let a${t} = index(o${t} + vec2i(x0, y0)) * ${inGroups};
  let b${t} = index(o${t} + vec2i(x1, y0)) * ${inGroups};
  let c${t} = index(o${t} + vec2i(x0, y1)) * ${inGroups};
  let d${t} = index(o${t} + vec2i(x1, y1)) * ${inGroups};
${lines(groups, (g) => `  var s${t}_${g} = ${V}(0);`)}`)}
  for (var i = 0; i < ${inGroups}; i++) {
    let w = (part * ${inGroups} + i) * ${outGroups};
${lines(tiles, (t) => `    let v${t} = src[a${t} + i] + sx * src[b${t} + i] + sy * (src[c${t} + i] + sx * src[d${t} + i]);`)}
${lines(groups, (g) => `    let w${g} = weights[w + ${g}]; ${tiles.map((t) => `s${t}_${g} += w${g} * v${t};`).join(' ')}`)}
  }
${lines(tiles, (t) => lines(groups, (g) => `  products[(row + ${t}) * ${perTile} + part * ${outGroups} + ${g}] = s${t}_${g};`))}
  workgroupBarrier();

  let right = fx % 2 == 1;
  let low = fx / 2 == 1;
  let offset = vec2i(fx % 2, fx / 2);
  let first = fy * ${own.length};
${lines(tiles, (t) =>
  lines(own, (g) => `  let r${t}_${g} = bias[first + ${g}] + ${combine(`row + ${t}`, `first + ${g}`)};`),
)}
${
  attention
    ? `${lines(tiles, (t) => lines(own, (g) => `  sums[((row + ${t}) * 4 + fx) * ${outGroups} + first + ${g}] = r${t}_${g};`))}
  workgroupBarrier();`
    : ''
}
${lines(tiles, (t) => {
  const guided = (g: number) =>
    `guide_bias[first + ${g}] + ${groups.map((i) => `guide[${i * outGroups} + first + ${g}] * f${i}`).join(' + ')}`;
  return `  {
    let p = corner + offset + vec2i(${2 * t}, 0);
    if (all(p < size)) {
      let at = index(p) * ${outGroups} + first;
${attention ? lines(groups, (i) => `      let f${i} = sums[((row + ${t}) * 4 + fx) * ${outGroups} + ${i}];`) : ''}
${lines(own, (g) =>
  attention
    ? `      dst[at + ${g}] = (r${t}_${g} + skip[at + ${g}]) * (${guided(g)});`
    : `      dst[at + ${g}] = ${relu ? `max(r${t}_${g}, ${V}(0))` : `r${t}_${g}`};`,
)}
    }
  }`;
})}
}`;
}

function naiveConv({ kernel, inChannels, outChannels, relu }: ConvLayer): string {
  const inStride = inChannels === 1 ? 1 : groupsOf4(inChannels) * 4;
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
${INDEX}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  for (var o = 0; o < ${outChannels}; o++) {
    var sum = bias[o];
    for (var i = 0; i < ${inChannels}; i++) {
      for (var ky = 0; ky < ${kernel}; ky++) {
        for (var kx = 0; kx < ${kernel}; kx++) {
          sum += weights[((o * ${inChannels} + i) * ${kernel} + ky) * ${kernel} + kx]
               * src[index(p + vec2i(kx, ky) - ${kernel >> 1}) * ${inStride} + i];
        }
      }
    }
    dst[index(p) * ${groupsOf4(outChannels) * 4} + o] = ${relu ? 'max(sum, 0.0)' : 'sum'};
  }
}`;
}

function packedConv(layer: ConvLayer, tuning: Kernel): string {
  const { kernel, inChannels, outChannels, relu, attention } = layer;
  const S = tuning.scalar;
  const V = `vec4<${S}>`;
  const [bw, bh] = tuning.block;
  const pad = kernel >> 1;
  const single = inChannels === 1;
  const inGroups = single ? 1 : groupsOf4(inChannels);
  const total = groupsOf4(outChannels);
  const outGroups = Math.min(tuning.outGroups ?? total, total);
  if (attention && outGroups !== total) throw new Error('Attention needs every output channel at once');
  const pixels = range(bw * bh).map((i) => ({ x: i % bw, y: Math.floor(i / bw), id: `${i % bw}${Math.floor(i / bw)}` }));
  const groups = range(outGroups);
  const sums = pixels.flatMap((p) => groups.map((g) => ({ p, g, name: `s${p.id}_${g}` })));
  const reach = range((bw + 2 * pad) * (bh + 2 * pad)).map((i) => {
    const [x, y] = [i % (bw + 2 * pad), Math.floor(i / (bw + 2 * pad))];
    return { x, y, name: `v${x}_${y}` };
  });

  // Local variables rather than arrays: the compiler keeps these in registers.
  const taps = range(kernel * kernel).map((tap) => {
    const [kx, ky] = [tap % kernel, Math.floor(tap / kernel)];
    return lines(groups, (g) => {
      const weight = `w${tap}_${g}`;
      const add = pixels.map((p) => `s${p.id}_${g} += ${weight} * v${p.x + kx}_${p.y + ky};`).join(' ');
      return `    let ${weight} = weights[w + ${tap * total + g}]; ${add}`;
    });
  });

  const finish = pixels.map((p) => {
    const value = (g: number) => `s${p.id}_${g}`;
    const at = `at${p.id}`;
    const guide = (g: number) =>
      `guide_bias[${g}] + ${groups.map((i) => `guide[${i * total + g}] * ${value(i)}`).join(' + ')}`;
    const store = (g: number) => {
      if (attention) return `    dst[${at} + ${g}] = (${value(g)} + skip[${at} + ${g}]) * (${guide(g)});`;
      return `    dst[${at} + ${g}${outGroups < total ? ' + first' : ''}] = ${relu ? `max(${value(g)}, ${V}(0))` : value(g)};`;
    };
    const inside = p.x || p.y ? `all(p + vec2i(${p.x}, ${p.y}) < size)` : 'true';
    return `  if (${inside}) {
    let ${at} = index(p + vec2i(${p.x}, ${p.y})) * ${total};
${lines(groups, store)}
  }`;
  });

  return /* wgsl */ `${header(tuning)}
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var<storage, read> src: array<${single ? S : V}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${V}>;
@group(0) @binding(3) var<storage, read> weights: array<${single ? V : `mat4x4<${S}>`}>;
@group(0) @binding(4) var<storage, read> bias: array<${V}>;
${
  attention
    ? `@group(0) @binding(5) var<storage, read> skip: array<${V}>;
@group(0) @binding(6) var<storage, read> guide: array<mat4x4<${S}>>;
@group(0) @binding(7) var<storage, read> guide_bias: array<${V}>;`
    : ''
}
${INDEX}

@compute @workgroup_size(${tuning.workgroup.join(', ')})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy) * vec2i(${bw}, ${bh});
  if (any(p >= size)) { return; }
${outGroups < total ? `  let first = i32(id.z) * ${outGroups};` : ''}
${lines(sums, ({ g, name }) => `  var ${name} = bias[${outGroups < total ? 'first + ' : ''}${g}];`)}
  let corner = index(p - ${pad}) * ${inGroups};
  let row = (size.x + ${2 * PAD}) * ${inGroups};
  for (var i = 0; i < ${inGroups}; i++) {
    let w = i * ${kernel * kernel * total}${outGroups < total ? ' + first' : ''};
${lines(reach, ({ x, y, name }) => `    let ${name} = src[corner + ${y} * row + ${x * inGroups} + i];`)}
${taps.join('\n')}
  }
${finish.join('\n')}
}`;
}

/** The SPANV2 ending: 5x5 over the input colors, plus 3x3 depthwise and 1x1 over the features. */
export function headShader({ inChannels, outChannels }: HeadLayer, kernel: Kernel): string {
  const S = kernel.scalar;
  const inGroups = range(groupsOf4(inChannels));
  const outGroups = range(groupsOf4(outChannels));
  return /* wgsl */ `${header(kernel)}
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var<storage, read> src: array<vec4<${S}>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<${S}>>;
@group(0) @binding(3) var<storage, read> pixels: array<vec4<${S}>>;
@group(0) @binding(4) var<storage, read> pixel_weights: array<mat4x4<${S}>>;
@group(0) @binding(5) var<storage, read> depth_weights: array<vec4<${S}>>;
@group(0) @binding(6) var<storage, read> point_weights: array<mat4x4<${S}>>;
${INDEX}

@compute @workgroup_size(${kernel.workgroup.join(', ')})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
${lines(outGroups, (g) => `  var s${g} = vec4<${S}>(0);`)}
  for (var tap = 0; tap < 25; tap++) {
    let color = pixels[index(p + vec2i(tap % 5, tap / 5) - 2)];
${lines(outGroups, (g) => `    s${g} += pixel_weights[tap * ${outGroups.length} + ${g}] * color;`)}
  }
${lines(inGroups, (g) => `  var f${g} = vec4<${S}>(0);`)}
  for (var tap = 0; tap < 9; tap++) {
    let at = index(p + vec2i(tap % 3, tap / 3) - 1) * ${inGroups.length};
${lines(inGroups, (g) => `    f${g} += depth_weights[tap * ${inGroups.length} + ${g}] * src[at + ${g}];`)}
  }
  let at = index(p) * ${outGroups.length};
${lines(
  outGroups,
  (g) => `  dst[at + ${g}] = s${g} + ${inGroups.map((i) => `point_weights[${i * outGroups.length + g}] * f${i}`).join(' + ')};`,
)}
}`;
}

/** Shrink the video frame to the working size and store what the model reads: brightness or color. */
export function prepareShader(kernel: Kernel, color: boolean): string {
  const S = kernel.scalar;
  return /* wgsl */ `${header(kernel)}
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var frame: texture_external;
@group(0) @binding(2) var smooth_sampler: sampler;
@group(0) @binding(3) var small: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var<storage, read_write> pixels: array<${color ? `vec4<${S}>` : S}>;
${LUMA}
${INDEX}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  let uv = (vec2f(p) + 0.5) / vec2f(size);
  let color = textureSampleBaseClampToEdge(frame, smooth_sampler, uv).rgb;
  textureStore(small, p, vec4f(color, 1.0));
  pixels[index(p)] = ${color ? `vec4<${S}>(vec4f(color, 0.0))` : `${S}(dot(color, LUMA))`};
}`;
}

/**
 * Draw the comparison. Left of the split is the frame stretched by the browser's usual filter; right
 * of it is the model output. For brightness-only models the color stays interpolated, since the eye
 * is far less sensitive to blurry color.
 */
export function presentShader(kernel: Kernel, scale: number, color: boolean): string {
  const S = kernel.scalar;
  const sub = scale * scale;
  const groups = groupsOf4(sub * (color ? 3 : 1));
  return /* wgsl */ `${header(kernel)}
struct View { size: vec2i, split: f32, unused: f32 }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var small: texture_2d<f32>;
@group(0) @binding(2) var smooth_sampler: sampler;
@group(0) @binding(3) var<storage, read> features: array<vec4<${S}>>;
${LUMA}

@vertex
fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1) * 4.0 - 1.0, f32(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}

fn feature(pixel: i32, channel: i32) -> f32 {
  return f32(features[pixel * ${groups} + channel / 4][channel % 4]);
}

@fragment
fn fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let uv = position.xy / vec2f(view.size * ${scale});
  let base = textureSampleLevel(small, smooth_sampler, uv, 0.0).rgb;
  if (uv.x < view.split) { return vec4f(base, 1.0); }
  let p = vec2i(position.xy);
  let cell = p / ${scale} + ${PAD};
  let pixel = cell.y * (view.size.x + ${2 * PAD}) + cell.x;
  let sub = p % ${scale};
  let channel = sub.y * ${scale} + sub.x;
  ${
    color
      ? `return vec4f(feature(pixel, channel), feature(pixel, channel + ${sub}), feature(pixel, channel + ${2 * sub}), 1.0);`
      : 'return vec4f(base + feature(pixel, channel) - dot(base, LUMA), 1.0);'
  }
}`;
}
