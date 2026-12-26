import type { ConvLayer } from './model';
import { groupsOf4 } from './weights';

/**
 * naive:      one number at a time, 32-bit. The starting point every optimization is compared with.
 *             Only safe on tiny inputs: at 640x360 it kept an RX 5500M busy so long that Windows
 *             reset the GPU.
 * packed:     four channels at a time with mat4x4 products, 32-bit.
 * packed-f16: the same shader in 16-bit. Less memory traffic, yet slower on some GPUs, so measure.
 */
export type Variant = 'naive' | 'packed' | 'packed-f16';

export const scalarOf = (variant: Variant) => (variant === 'packed-f16' ? 'f16' : 'f32');
const header = (variant: Variant) => (scalarOf(variant) === 'f16' ? 'enable f16;\n' : '');

const LUMA = 'const LUMA = vec3f(0.299, 0.587, 0.114);';

/** Every variant writes features as [y][x][channel], with channels padded to a multiple of 4. */
export function convShader(layer: ConvLayer, variant: Variant): string {
  return variant === 'naive' ? naiveConv(layer) : packedConv(layer, variant);
}

function naiveConv({ kernel, inChannels, outChannels, relu }: ConvLayer): string {
  const inStride = inChannels === 1 ? 1 : groupsOf4(inChannels) * 4;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@group(0) @binding(4) var<uniform> size: vec2i;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  for (var o = 0; o < ${outChannels}; o++) {
    var sum = bias[o];
    for (var i = 0; i < ${inChannels}; i++) {
      for (var ky = 0; ky < ${kernel}; ky++) {
        for (var kx = 0; kx < ${kernel}; kx++) {
          let s = p + vec2i(kx, ky) - ${kernel >> 1};
          if (any(s < vec2i(0)) || any(s >= size)) { continue; }
          sum += weights[((o * ${inChannels} + i) * ${kernel} + ky) * ${kernel} + kx]
               * src[(s.y * size.x + s.x) * ${inStride} + i];
        }
      }
    }
    dst[(p.y * size.x + p.x) * ${groupsOf4(outChannels) * 4} + o] = ${relu ? 'max(sum, 0.0)' : 'sum'};
  }
}`;
}

function packedConv({ kernel, inChannels, outChannels, relu }: ConvLayer, variant: Variant): string {
  const S = scalarOf(variant);
  const single = inChannels === 1;
  const inGroups = single ? 1 : groupsOf4(inChannels);
  const outGroups = groupsOf4(outChannels);
  // One local variable per output group: the compiler keeps these in registers, unlike an indexed array.
  const eachGroup = (line: (g: number) => string) => Array.from({ length: outGroups }, (_, g) => line(g)).join('\n');
  return /* wgsl */ `${header(variant)}
@group(0) @binding(0) var<storage, read> src: array<${single ? S : `vec4<${S}>`}>;
@group(0) @binding(1) var<storage, read> weights: array<${single ? `vec4<${S}>` : `mat4x4<${S}>`}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<${S}>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<${S}>>;
@group(0) @binding(4) var<uniform> size: vec2i;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
${eachGroup((g) => `  var sum${g} = bias[${g}];`)}
  for (var ky = 0; ky < ${kernel}; ky++) {
    let sy = p.y + ky - ${kernel >> 1};
    if (sy < 0 || sy >= size.y) { continue; }
    for (var kx = 0; kx < ${kernel}; kx++) {
      let sx = p.x + kx - ${kernel >> 1};
      if (sx < 0 || sx >= size.x) { continue; }
      let pixel = (sy * size.x + sx) * ${inGroups};
      var w = (ky * ${kernel} + kx) * ${inGroups * outGroups};
      for (var i = 0; i < ${inGroups}; i++) {
        let value = src[pixel + i];
${eachGroup((g) => `        sum${g} += weights[w + ${g}] * value;`)}
        w += ${outGroups};
      }
    }
  }
  let at = (p.y * size.x + p.x) * ${outGroups};
${eachGroup((g) => `  dst[at + ${g}] = ${relu ? `max(sum${g}, vec4<${S}>(0))` : `sum${g}`};`)}
}`;
}

/** Shrink the video frame to the working size and extract the brightness channel the model reads. */
export function prepareShader(variant: Variant): string {
  const S = scalarOf(variant);
  return /* wgsl */ `${header(variant)}
@group(0) @binding(0) var frame: texture_external;
@group(0) @binding(1) var smooth_sampler: sampler;
@group(0) @binding(2) var small: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<storage, read_write> luma: array<${S}>;
@group(0) @binding(4) var<uniform> size: vec2i;
${LUMA}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  if (any(p >= size)) { return; }
  let uv = (vec2f(p) + 0.5) / vec2f(size);
  let color = textureSampleBaseClampToEdge(frame, smooth_sampler, uv).rgb;
  textureStore(small, p, vec4f(color, 1.0));
  luma[p.y * size.x + p.x] = ${S}(dot(color, LUMA));
}`;
}

/**
 * Draw the comparison. Left of the split is the frame stretched by the browser's usual filter; right
 * of it, the brightness is replaced by the model output. Color stays interpolated, since the eye is
 * far less sensitive to blurry color.
 */
export function presentShader(variant: Variant, scale: number): string {
  const S = scalarOf(variant);
  return /* wgsl */ `${header(variant)}
struct View { size: vec2i, split: f32, unused: f32 }
@group(0) @binding(0) var small: texture_2d<f32>;
@group(0) @binding(1) var smooth_sampler: sampler;
@group(0) @binding(2) var<storage, read> features: array<vec4<${S}>>;
@group(0) @binding(3) var<uniform> view: View;
${LUMA}

@vertex
fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1) * 4.0 - 1.0, f32(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fragment(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let uv = position.xy / vec2f(view.size * ${scale});
  let base = textureSampleLevel(small, smooth_sampler, uv, 0.0).rgb;
  if (uv.x < view.split) { return vec4f(base, 1.0); }
  let p = vec2i(position.xy);
  let cell = p / ${scale};
  let sub = p % ${scale};
  let channel = sub.y * ${scale} + sub.x;
  let at = (cell.y * view.size.x + cell.x) * ${groupsOf4(scale * scale)} + channel / 4;
  let sharp = f32(features[at][channel % 4]);
  return vec4f(base + sharp - dot(base, LUMA), 1.0);
}`;
}
