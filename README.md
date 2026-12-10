# webgpu-marigold

[Marigold v1.1](https://marigoldcomputervision.github.io/) (PRS-ETH) running in the browser with
[onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) on WebGPU. From one photo it predicts:

| task | maps |
|---|---|
| `depth` | affine-invariant depth, 0 near .. 1 far |
| `normals` | camera-space normals (x right, y up, z towards the camera) |
| `appearance` | albedo (sRGB), roughness and metallic (linear) |

It runs the diffusers pipelines (`MarigoldDepthPipeline`, `MarigoldNormalsPipeline`, `MarigoldIntrinsicsPipeline`,
ensemble size 1) as fp16 ONNX models: 4 DDIM steps, 768 px processing resolution.

- Live in threepipe: [marigold-relight example](https://dev.threepipe.org/examples/marigold-relight/) (relights the photo in 3D with the maps)
- Test page (compares with fp32 references): https://files.threepipe.org/p/marigold-webgpu/test/
- Model set and how the models were made: [models/README.md](models/README.md)

## Use

```js
import * as ort from 'onnxruntime-web/webgpu'
import {MarigoldWeb} from 'https://files.threepipe.org/p/marigold-webgpu/v0.1.0/marigold-webgpu.js'

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
if (!await MarigoldWeb.isSupported()) throw new Error('needs WebGPU with shader-f16')

const mg = new MarigoldWeb({ort})
await mg.load('normals', p => console.log(p.key, p.loaded, '/', p.total))
const {data, width, height} = ctx.getImageData(0, 0, w, h) // RGBA, rows top to bottom
const r = await mg.predict(data, width, height, {task: 'normals'})
r.maps.normals // Float32Array, H*W*3, in [-1, 1]
await mg.dispose() // frees the GPU memory
```

`maps.normals` and `maps.albedo` are H×W×3 interleaved; `maps.depth`, `maps.roughness` and `maps.metallic` are H×W.
All are at the input size unless `matchInputResolution: false`.

Options of `predict`: `steps` (4), `resolution` (768), `seed`, `noise` (the initial noise, for tests),
`decoder: 'tiny'` (TAESD: 14x faster decode, approximate; `load(task, cb, {decoder: 'tiny'})` first), `onStep`.

### Cost

- Requires WebGPU with the `shader-f16` feature (`MarigoldWeb.isSupported()` checks it). Tested in Chrome 157 on an Apple M4 Pro.
- Download: about 160 MB shared (VAE) plus 1.73 GB per task. Kept in the Cache API (`cacheName`) where the page
  can use it; not on `http:` or in sandboxed (opaque-origin) pages.
- GPU memory: about 2 to 3 GB while a task is loaded (the UNet weights are 1.73 GB); `load` releases the other tasks' UNets.
- Time (Apple M4 Pro, Chrome 157, 768 px, 4 steps): about 3.2 s for depth or normals, 4.3 s for appearance.

## CDN

The built module is on threepipe cloud:

- `https://files.threepipe.org/p/marigold-webgpu/v<version>/marigold-webgpu.js` (and `.d.ts`), pinned
- `https://files.threepipe.org/p/marigold-webgpu/marigold-webgpu.js`, latest (used by the pages)
- the models: `https://files.threepipe.org/p/marigold-webgpu/models/v1.1-fp16-r2.json` (the default `models`)

`npm run upload` builds and uploads the module and the pages (needs `TP_CLOUD_KEY` in `~/.config/threepipe-cloud/.env`).

## Layout

| path | |
|---|---|
| `src/marigold-webgpu.ts` | the module: preprocessing, DDIM, model loading, post-processing (only needs onnxruntime-web) |
| `pages/test/` | parity test against fp32 diffusers references (data on the CDN under `test/data/`) |
| `pages/bench/` | per-model timing page |
| `models/README.md` | the model set: IO of each model, graph rewrites, measurements, licences |
| `scripts/` | Python: export from diffusers, fp16 + sharding, ORT fusions, references, uploads ([scripts/README.md](scripts/README.md)) |

## Licences

- This code: Apache-2.0 ([LICENSE](LICENSE)).
- The Marigold v1.1 models: CreativeML Open RAIL++-M ([models/LICENSE-models.txt](models/LICENSE-models.txt)); its use
  restrictions apply to the converted models and to anything built on them.
- TAESD (optional decoder): MIT, by madebyollin.
- Paper: Ke et al., "Marigold: Affordable Adaptation of Diffusion-Based Image Generators for Image Analysis", arXiv 2505.09358.
