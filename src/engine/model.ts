export interface ConvLayer {
  kernel: number;
  inChannels: number;
  outChannels: number;
  relu: boolean;
  /** Offsets into the weight file, counted in floats. Weights are stored as [out][in][ky][kx]. */
  weightOffset: number;
  biasOffset: number;
}

export interface Model {
  name: string;
  scale: number;
  layers: ConvLayer[];
  data: Float32Array<ArrayBuffer>;
}

export async function loadModel(baseUrl: string): Promise<Model> {
  const [manifest, weights] = await Promise.all([fetch(`${baseUrl}.json`), fetch(`${baseUrl}.bin`)]);
  if (!manifest.ok || !weights.ok) throw new Error(`Không tải được model ${baseUrl}`);
  return { ...(await manifest.json()), data: new Float32Array(await weights.arrayBuffer()) };
}

/** Multiply-accumulate operations needed for one input pixel. */
export function macsPerPixel(model: Model): number {
  return model.layers.reduce((sum, l) => sum + l.kernel ** 2 * l.inChannels * l.outChannels, 0);
}
