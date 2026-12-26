# Third-party material

| What | Source | License |
|---|---|---|
| Model weights in `public/models` and `scripts/super-resolution-10.onnx` | [ONNX Model Zoo, Sub-Pixel CNN](https://github.com/onnx/models/tree/main/validated/vision/super_resolution/sub_pixel_cnn_2016) | Apache 2.0 |
| Sample clip `public/samples/big-buck-bunny-360p.mp4` | Big Buck Bunny © Blender Foundation, [peach.blender.org](https://peach.blender.org), via [test-videos.co.uk](https://test-videos.co.uk) | CC BY 3.0 |
| ONNX Runtime Web, used only by the benchmark page | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT |

The ONNX file was modified: the input size was made dynamic and the final reshape steps were replaced by an
equivalent `DepthToSpace`. `scripts/convert_model.py` makes the change and checks that the results match.
