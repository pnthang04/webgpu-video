# Third-party material

| What | Source | License |
|---|---|---|
| SPANV2 weights: `scripts/spanv2-x4.pth` and `public/models/spanv2-x4.*`; `spanv2h-x4` is fine-tuned from them | [NTIRE 2026 Efficient SR](https://github.com/Amazingren/NTIRE2026_ESR), team XiaomiMM | MIT |
| ESPCN weights: `scripts/super-resolution-10.onnx` and `public/models/espcn-x3.*` | [ONNX Model Zoo, Sub-Pixel CNN](https://github.com/onnx/models/tree/main/validated/vision/super_resolution/sub_pixel_cnn_2016) | Apache 2.0 |
| Sample clip `public/samples/big-buck-bunny-360p.mp4` | Big Buck Bunny © Blender Foundation, [peach.blender.org](https://peach.blender.org), via [test-videos.co.uk](https://test-videos.co.uk) | CC BY 3.0 |
| mp4box.js, reads MP4 files in the browser | [gpac/mp4box.js](https://github.com/gpac/mp4box.js) | BSD 3-Clause |
| ONNX Runtime Web, used only by the benchmark page | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT |

Changes to the models: `scripts/convert_espcn.py` made the ESPCN input size dynamic and replaced its final reshape
steps by an equivalent `DepthToSpace`. `scripts/convert_spanv2.py` rebuilds SPANV2 as ONNX and merges neighbouring
linear steps for the engine. Both check that the results match.

Not in this repository, but downloaded by the scripts:

| What | Source | License |
|---|---|---|
| Test frames of Big Buck Bunny, Sintel and Tears of Steel (crops of the first and last are in `docs/images/quality.webp`), © Blender Foundation | [media.xiph.org](https://media.xiph.org) | CC BY 3.0 |
| Training frames from the REDS dataset, Nah et al., NTIRE 2019 | [REDS](https://seungjunnah.github.io/Datasets/reds.html) | CC BY 4.0 |
