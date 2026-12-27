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
  /** Store features in 16 bits but still calculate in 32. */
  halfStorage?: boolean;
  /** Store all pixels of one channel group together, instead of all channels of one pixel. */
  planar?: boolean;
  /** Only recompute the parts of the picture that changed since the last frame. See `cellsShader`. */
  sparse?: boolean;
}

/** Size in pixels of the pieces of the picture that are recomputed or kept as a whole. */
export const CELL = [8, 16] as const;
/** Marks on a cell: compute it in the layers before the last one, and in the last one. */
const IN_LAYERS = 1;
const IN_OUTPUT = 2;

const cellOf = (pixel: string) =>
  `(${pixel}.y / ${CELL[1]}) * ((size.x + ${CELL[0] - 1}) / ${CELL[0]}) + ${pixel}.x / ${CELL[0]}`;
/**
 * Leave early where nothing changed. An indirect dispatch of only the marked cells sounds better but
 * added 0.4 ms to every layer on an RX 5500M, more than starting and leaving all these invocations.
 */
const skipUnless = (mark: number) => `  if ((cells[${cellOf('p')}] & ${mark}) == 0) { return; }`;
const cellsBinding = (binding: number) => `@group(0) @binding(${binding}) var<storage, read> cells: array<u32>;`;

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

/** How features are stored: the element type, how to read and write one, and where it is. */
function storage({ scalar, halfStorage, planar }: Kernel) {
  const half = halfStorage && scalar === 'f32';
  return {
    type: half ? 'vec2u' : `vec4<${scalar}>`,
    read: (value: string) => (half ? `unhalf(${value})` : value),
    write: (value: string) => (half ? `half(${value})` : value),
    /** Address of channel group `g` of a pixel. `pixel` and `g` are expressions. */
    at: (pixel: string, g: string | number, groups: number) =>
      planar ? `(${pixel}) + (${g}) * plane` : `(${pixel}) * ${groups} + ${g}`,
    plane: planar ? `  let plane = (size.x + ${2 * PAD}) * (size.y + ${2 * PAD});` : '',
    functions: half
      ? `fn unhalf(v: vec2u) -> vec4f { return vec4f(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn half(v: vec4f) -> vec2u { return vec2u(pack2x16float(v.xy), pack2x16float(v.zw)); }`
      : '',
  };
}

/** Bytes of one group of 4 channels. */
export const groupBytes = ({ scalar, halfStorage }: Kernel) => (scalar === 'f16' || halfStorage ? 8 : 16);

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
  return kernel.naive ? naiveConv(layer) : packedConv(layer, kernel);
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
  const store = storage(tuning);
  const [bw, bh] = tuning.block;
  const pad = kernel >> 1;
  const single = inChannels === 1;
  // The input image is always stored as is: one value per pixel, or one vec4 for color.
  const plain = inChannels <= 4;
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
    const save = (g: number) => {
      const address = store.at(at, outGroups < total ? `first + ${g}` : g, total);
      const result = attention
        ? `(${value(g)} + ${store.read(`skip[${address}]`)}) * (${guide(g)})`
        : relu
          ? `max(${value(g)}, ${V}(0))`
          : value(g);
      return `    dst[${address}] = ${store.write(result)};`;
    };
    const inside = p.x || p.y ? `all(p + vec2i(${p.x}, ${p.y}) < size)` : 'true';
    return `  if (${inside}) {
    let ${at} = index(p + vec2i(${p.x}, ${p.y}));
${lines(groups, save)}
  }`;
  });

  return /* wgsl */ `${header(tuning)}
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var<storage, read> src: array<${plain ? (single ? S : V) : store.type}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${store.type}>;
@group(0) @binding(3) var<storage, read> weights: array<${single ? V : `mat4x4<${S}>`}>;
@group(0) @binding(4) var<storage, read> bias: array<${V}>;
${
  attention
    ? `@group(0) @binding(5) var<storage, read> skip: array<${store.type}>;
@group(0) @binding(6) var<storage, read> guide: array<mat4x4<${S}>>;
@group(0) @binding(7) var<storage, read> guide_bias: array<${V}>;`
    : ''
}
${tuning.sparse ? cellsBinding(attention ? 8 : 5) : ''}
${INDEX}
${store.functions}

@compute @workgroup_size(${tuning.workgroup.join(', ')})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy) * vec2i(${bw}, ${bh});
  if (any(p >= size)) { return; }
${tuning.sparse ? skipUnless(IN_LAYERS) : ''}
${outGroups < total ? `  let first = i32(id.z) * ${outGroups};` : ''}
${lines(sums, ({ g, name }) => `  var ${name} = bias[${outGroups < total ? 'first + ' : ''}${g}];`)}
  let corner = index(p - ${pad});
  let row = size.x + ${2 * PAD};
${store.plane}
  for (var i = 0; i < ${inGroups}; i++) {
    let w = i * ${kernel * kernel * total}${outGroups < total ? ' + first' : ''};
${lines(reach, ({ x, y, name }) => {
  const value = `src[${plain ? `corner + ${y} * row + ${x}` : store.at(`corner + ${y} * row + ${x}`, 'i', inGroups)}]`;
  return `    let ${name} = ${plain ? value : store.read(value)};`;
})}
${taps.join('\n')}
  }
${finish.join('\n')}
}`;
}

/** The SPANV2 ending: 5x5 over the input colors, plus 3x3 depthwise and 1x1 over the features. */
export function headShader({ inChannels, outChannels }: HeadLayer, kernel: Kernel): string {
  const S = kernel.scalar;
  const store = storage(kernel);
  const inGroups = range(groupsOf4(inChannels));
  const outGroups = range(groupsOf4(outChannels));
  return /* wgsl */ `${header(kernel)}
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var<storage, read> src: array<${store.type}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${store.type}>;
@group(0) @binding(3) var<storage, read> pixels: array<vec4<${S}>>;
@group(0) @binding(4) var<storage, read> pixel_weights: array<mat3x4<${S}>>;
@group(0) @binding(5) var<storage, read> depth_weights: array<vec4<${S}>>;
@group(0) @binding(6) var<storage, read> point_weights: array<mat4x4<${S}>>;
${kernel.sparse ? cellsBinding(7) : ''}
${INDEX}
${store.functions}

@compute @workgroup_size(${kernel.workgroup.join(', ')})
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
${kernel.sparse ? skipUnless(IN_OUTPUT) : ''}
${store.plane}
${lines(outGroups, (g) => `  var s${g} = vec4<${S}>(0);`)}
  for (var tap = 0; tap < 25; tap++) {
    let color = pixels[index(p + vec2i(tap % 5, tap / 5) - 2)].rgb;
${lines(outGroups, (g) => `    s${g} += pixel_weights[tap * ${outGroups.length} + ${g}] * color;`)}
  }
${lines(inGroups, (g) => `  var f${g} = vec4<${S}>(0);`)}
  for (var tap = 0; tap < 9; tap++) {
    let at = index(p + vec2i(tap % 3, tap / 3) - 1);
${lines(inGroups, (g) => `    f${g} += depth_weights[tap * ${inGroups.length} + ${g}] * ${store.read(`src[${store.at('at', g, inGroups.length)}]`)};`)}
  }
  let pixel = index(p);
${lines(outGroups, (g) => {
  const point = inGroups.map((i) => `point_weights[${i * outGroups.length + g}] * f${i}`).join(' + ');
  return `  dst[${store.at('pixel', g, outGroups.length)}] = ${store.write(`s${g} + ${point}`)};`;
})}
}`;
}

/** Shrink the video frame to the working size and store what the model reads: brightness or color. */
export function prepareShader(kernel: Kernel, color: boolean, input = 'texture_external'): string {
  const S = kernel.scalar;
  return /* wgsl */ `${header(kernel)}
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var frame: ${input};
@group(0) @binding(2) var smooth_sampler: sampler;
@group(0) @binding(3) var small: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var<storage, read_write> pixels: array<${color ? `vec4<${S}>` : S}>;
${kernel.sparse ? '@group(0) @binding(5) var<storage, read_write> changed: array<atomic<u32>>;' : ''}
${LUMA}
${INDEX}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  let uv = (vec2f(p) + 0.5) / vec2f(size);
  let color = textureSampleBaseClampToEdge(frame, smooth_sampler, uv).rgb;
  textureStore(small, p, vec4f(color, 1.0));
  let value = ${color ? `vec4<${S}>(vec4f(color, 0.0))` : `${S}(dot(color, LUMA))`};
${kernel.sparse ? `  if (any(pixels[index(p)] != value)) { atomicStore(&changed[${cellOf('p')}], 1); }` : ''}
  pixels[index(p)] = value;
}`;
}

/**
 * Mark the cells to recompute. `reach` is how many pixels away the model looks. A changed pixel
 * changes the output up to that far away. The layers before the last one need the same margin again:
 * their earlier results were overwritten, so what surrounds the marked cells is wrong, and every
 * layer lets that creep in by one more pixel. With both margins the result is exactly the same as
 * when the whole picture is recomputed.
 */
export function cellsShader(reach: number): string {
  const [x, y] = CELL.map((size) => Math.ceil(reach / size));
  return /* wgsl */ `
@group(0) @binding(0) var<uniform> size: vec2i;
@group(0) @binding(1) var<storage, read> changed: array<u32>;
@group(0) @binding(2) var<storage, read_write> cells: array<u32>;
@group(0) @binding(3) var<storage, read_write> marked: atomic<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let cell = vec2i(id.xy);
  let count = (size + vec2i(${CELL[0] - 1}, ${CELL[1] - 1})) / vec2i(${CELL.join(', ')});
  if (any(cell >= count)) { return; }
  var marks = 0u;
  for (var y = max(cell.y - ${2 * y}, 0); y <= min(cell.y + ${2 * y}, count.y - 1); y++) {
    for (var x = max(cell.x - ${2 * x}, 0); x <= min(cell.x + ${2 * x}, count.x - 1); x++) {
      if (changed[y * count.x + x] == 0) { continue; }
      marks |= ${IN_LAYERS};
      if (all(abs(vec2i(x, y) - cell) <= vec2i(${x}, ${y}))) { marks |= ${IN_OUTPUT}; }
    }
  }
  cells[cell.y * count.x + cell.x] = marks;
  if (marks != 0) { atomicAdd(&marked, 1); }
}`;
}

/**
 * Draw the comparison. Left of the split is the frame stretched by the browser's usual filter; right
 * of it is the model output. For brightness-only models the color stays interpolated, since the eye
 * is far less sensitive to blurry color.
 */
export function presentShader(kernel: Kernel, scale: number, color: boolean): string {
  const store = storage(kernel);
  const sub = scale * scale;
  const groups = groupsOf4(sub * (color ? 3 : 1));
  return /* wgsl */ `${header(kernel)}
struct View { size: vec2i, split: f32, unused: f32 }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var small: texture_2d<f32>;
@group(0) @binding(2) var smooth_sampler: sampler;
@group(0) @binding(3) var<storage, read> features: array<${store.type}>;
${LUMA}
${store.functions}

@vertex
fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1) * 4.0 - 1.0, f32(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}

fn feature(pixel: i32, channel: i32) -> f32 {
  let size = view.size;
${store.plane}
  let group = ${store.read(`features[${store.at('pixel', 'channel / 4', groups)}]`)};
  return f32(group[channel % 4]);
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
