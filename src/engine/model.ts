export interface ConvLayer {
  kernel: number;
  inChannels: number;
  outChannels: number;
  relu: boolean;
  /** Offsets into the weight file, counted in floats. Weights are stored as [out][in][ky][kx]. */
  weightOffset: number;
  biasOffset: number;
  /**
   * SPANV2 block ending: with f the convolution result and x the output of layer `skip`, write
   * (f + x) * (weights · f + bias). The weights are a 1x1 convolution stored as [out][in].
   */
  attention?: { skip: number; weightOffset: number; biasOffset: number };
}

/**
 * SPANV2 ending: a 5x5 convolution of the input colors, plus a 3x3 depthwise and a 1x1 convolution
 * of the last features.
 */
export interface HeadLayer {
  inChannels: number;
  outChannels: number;
  /** [out][color][5][5] */
  pixelWeightOffset: number;
  /** [in][3][3] */
  depthWeightOffset: number;
  /** [out][in] */
  pointWeightOffset: number;
}

export interface Model {
  name: string;
  scale: number;
  layers: ConvLayer[];
  /** Models with a head read and write color. The others only handle brightness. */
  head?: HeadLayer;
  data: Float32Array<ArrayBuffer>;
}

export async function loadModel(baseUrl: string): Promise<Model> {
  const [manifest, weights] = await Promise.all([fetch(`${baseUrl}.json`), fetch(`${baseUrl}.bin`)]);
  if (!manifest.ok || !weights.ok) throw new Error(`Không tải được model ${baseUrl}`);
  return { ...(await manifest.json()), data: new Float32Array(await weights.arrayBuffer()) };
}

/** Numbers per input pixel: 1 for brightness, 3 for color. */
export const inputChannels = (model: Model) => model.layers[0].inChannels;

/** How many pixels away an input pixel can still change the output. */
export const reach = ({ layers, head }: Pick<Model, 'layers' | 'head'>) =>
  layers.reduce((sum, layer) => sum + (layer.kernel >> 1), 0) + (head ? 1 : 0);

/** Multiply-accumulate operations needed for one input pixel. */
export function macsPerPixel({ layers, head }: Model): number {
  const convs = layers.reduce(
    (sum, l) => sum + l.kernel ** 2 * l.inChannels * l.outChannels + (l.attention ? l.outChannels ** 2 : 0),
    0,
  );
  return convs + (head ? 75 * head.outChannels + 9 * head.inChannels + head.inChannels * head.outChannels : 0);
}

/** Which model the demo runs. Changing `live` rolls out or rolls back a model; CI checks it first. */
export interface Registry {
  live: string;
}

export async function loadRegistry(baseUrl: string): Promise<Registry> {
  const response = await fetch(`${baseUrl}/registry.json`, { cache: 'no-cache' });
  if (!response.ok) throw new Error('Không tải được danh sách model');
  return response.json();
}
