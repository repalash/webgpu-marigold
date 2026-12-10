# webgpu-marigold

[![npm](https://img.shields.io/npm/v/webgpu-marigold)](https://www.npmjs.com/package/webgpu-marigold)
[![CI](https://github.com/repalash/webgpu-marigold/actions/workflows/ci.yml/badge.svg)](https://github.com/repalash/webgpu-marigold/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Depth, surface normals, albedo, roughness and metallic from a single photo, **in the browser**:
[Marigold v1.1](https://marigoldcomputervision.github.io/) by PRS-ETH, running with
[onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) on WebGPU. The photo never leaves the machine.

**[Try the demo](https://files.threepipe.org/p/marigold-webgpu/demo/)** · [Relight a photo in 3D (threepipe)](https://dev.threepipe.org/examples/marigold-relight/) · [npm](https://www.npmjs.com/package/webgpu-marigold)

![A photo and the maps predicted from it in the browser: depth, normals, albedo, roughness, metallic](https://raw.githubusercontent.com/repalash/webgpu-marigold/main/docs/images/maps.jpg)

<sub>Computed by this package in Chrome on an Apple M4 Pro (768 px, 4 steps). Photo by Viaceslav Kat on
[Pexels](https://www.pexels.com/photo/gray-fabric-sofa-placed-indoor-1571468/).</sub>

The maps are enough to relight the photo: the [threepipe example](https://dev.threepipe.org/examples/marigold-relight/)
turns the depth into a mesh and the rest into a PBR material, lit by a point light that follows the pointer.

![The photo relit in 3D with threepipe, a light moving across it](https://raw.githubusercontent.com/repalash/webgpu-marigold/main/docs/images/relight.webp)

## What it computes

| task | output | |
|---|---|---|
| `depth` | `depth` H×W | affine-invariant depth, 0 near .. 1 far |
| `normals` | `normals` H×W×3 | unit vectors in camera space: x right, y up, z towards the camera |
| `appearance` | `albedo` H×W×3, `roughness` H×W, `metallic` H×W | albedo in sRGB, roughness and metallic linear, all 0..1 |
| `lighting` | `albedo`, `shading`, `residual`, each H×W×3 | linear: photo ≈ albedo × shading + residual; albedo is absolute, shading and residual are up to a scale |

It runs the same steps as the diffusers pipelines (`MarigoldDepthPipeline`, `MarigoldNormalsPipeline`,
`MarigoldIntrinsicsPipeline`, ensemble size 1): resize to 768 px, VAE encode, 4 DDIM steps of the task's UNet, VAE decode,
post-processing. In fp16 on WebGPU the maps are within 42 to 53 dB PSNR of an fp32 diffusers run with the same noise.

### Light of a photo

The `lighting` maps and the normals give the light in a photo, to relight it or to light a 3D scene like it:

```js
import {fitLighting, shadingScale} from 'webgpu-marigold'
const L = await mg.predict(rgba, w, h, {task: 'lighting'}) // albedo, shading, residual
const N = await mg.predict(rgba, w, h, {task: 'normals'})
const k = shadingScale(rgba, L.maps.albedo, L.maps.shading) // photo ≈ albedo * k * shading
const S = L.maps.shading.map(v => v * k)
const light = fitLighting(N.maps.normals, S) // irradiance = π * S
light.sh.forEach((c, i) => probe.sh.coefficients[i].set(...c)) // three.js LightProbe
sun.position.fromArray(light.direction); sun.color.setRGB(...light.directional) // DirectionalLight, intensity 1
```

| function | |
|---|---|
| `shadingScale(photo, albedo, shading, step?)` | the scale k for which photo ≈ albedo · k · shading (median luminance ratio, so highlights don't pull it) |
| `fitLighting(normals, shading, {step, mask, ridge}?)` | least squares fit of the irradiance π · shading: 9 SH coefficients in three.js `LightProbe` convention, and an ambient + main light (direction, irradiance) with its fit error. Directions are in the camera frame of the normals |
| `shIrradianceBasis(x, y, z)` | the 9 basis values of three.js `shGetIrradianceAt` |
| `srgbToLinear`, `linearToSrgb` | per channel, 0..1 |

[examples/marigold-relight](https://dev.threepipe.org/examples/marigold-relight/) in threepipe uses them to relight a
photo: the photo times a gain, minus the estimated main light where the photo has it, plus the lights added in 3D, so
with no edit the render is the photo.

## Install

```bash
npm install webgpu-marigold onnxruntime-web
```

or from a CDN, without a build step:

```html
<script type="importmap">
{ "imports": {
  "onnxruntime-web/webgpu": "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs",
  "webgpu-marigold": "https://cdn.jsdelivr.net/npm/webgpu-marigold@0.1.0/dist/marigold-webgpu.js"
} }
</script>
```

The build is also on threepipe cloud: `https://files.threepipe.org/p/marigold-webgpu/v0.1.0/marigold-webgpu.js`.

## Use

```js
import * as ort from 'onnxruntime-web/webgpu'
import {MarigoldWeb} from 'webgpu-marigold'

// where onnxruntime-web finds its .wasm files (a bundler may copy them; a CDN works too)
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'

if (!await MarigoldWeb.isSupported()) throw new Error('needs WebGPU with shader-f16')

const marigold = new MarigoldWeb({ort})
await marigold.load('normals', p => console.log(`${p.key} ${p.loaded} / ${p.total} bytes`))

const {data, width, height} = ctx.getImageData(0, 0, w, h) // RGBA, rows top to bottom
const result = await marigold.predict(data, width, height, {task: 'normals'})
result.maps.normals // Float32Array, width * height * 3, in [-1, 1]

await marigold.dispose() // releases the GPU memory of the models
```

### API

`new MarigoldWeb({ort, models?, cacheName?, provider?, optimization?})`

- `ort`: the onnxruntime-web module (the WebGPU build).
- `models`: URL of the model set index. Defaults to the hosted fp16 set (`MARIGOLD_MODELS`).
- `cacheName`: Cache API store for the model files, or `null`. Default `'marigold-v1.1-fp16'`.

| method | |
|---|---|
| `MarigoldWeb.isSupported()` | resolves true when WebGPU with `shader-f16` is available |
| `load(task, onProgress?, {decoder?, keepOthers?})` | downloads (or reads from the cache) and creates the models of a task. Other tasks' UNets are released unless `keepOthers` |
| `predict(rgba, width, height, options?)` | runs a task; resolves `{width, height, maps, timings}` |
| `downloadSize(task, decoder?)` | bytes `load` would fetch |
| `unload(task)`, `dispose()` | release a task's UNet, or all models |

Options of `predict`:

| option | default | |
|---|---|---|
| `task` | `'normals'` | `'depth'`, `'normals'`, `'appearance'` or `'lighting'` |
| `steps` | `4` | DDIM steps (1 and 2 work, with less detail) |
| `resolution` | `768` | processing size of the long edge |
| `seed` | `2024` | seed of the initial noise |
| `decoder` | `'full'` | `'tiny'`: [TAESD](https://github.com/madebyollin/taesd), about 14x faster decode, approximate. Load it with `load(task, cb, {decoder: 'tiny'})` |
| `matchInputResolution` | `true` | resize the maps to the input size, else they are at the processing resolution |
| `noise` | | the initial noise instead of the seed (tests) |
| `onStep` | | `(step, steps) => void` |

## Requirements and cost

- A browser with WebGPU and its `shader-f16` feature (`MarigoldWeb.isSupported()` checks both). Tested in Chrome 157 on an Apple M4 Pro; reports from other browsers and GPUs are welcome.
- Download: about 160 MB shared (VAE) plus 1.73 GB per task (fp16 UNet). Stored with the Cache API when the page can use it
  (not on `http:` other than localhost, and not in sandboxed pages).
- GPU memory: about 2 to 3 GB with one task loaded.
- Time with the models loaded, Chrome 157 on an Apple M4 Pro, 768 px, 4 steps (it varies with what else the GPU is doing):

| task | total | |
|---|---|---|
| depth | about 3.3 s | encode 0.6 s, 4 UNet steps 1.9 s, decode 1.0 s |
| normals | about 3.3 s | the same |
| appearance | about 4.3 s | two targets to decode (albedo, material) |
| appearance, tiny decoder | about 2.8 s | decode 0.1 s per target |
| lighting | about 6 s | three targets to decode (albedo, shading, residual) |

## Models

The converted models are hosted on threepipe cloud and listed in an index
([`v1.1-fp16-r2.json`](https://files.threepipe.org/p/marigold-webgpu/models/v1.1-fp16-r2.json)); the files are
immutable and cached for a year. They are the Marigold v1.1 checkpoints exported to ONNX, in fp16, with the attention
and GroupNorm fused into the kernels the onnxruntime WebGPU backend has. [models/README.md](models/README.md) lists
the inputs and outputs of each model, the graph changes and their measured accuracy; [scripts/](scripts/) has the
Python that builds them, to host your own copy (`new MarigoldWeb({ort, models: 'https://…/models.json'})`).

## Develop

```bash
npm install
npm run dev   # http://localhost:8790/demo/, /test/ (parity with fp32 references), /bench/ (per-model timing)
npm test      # unit tests of the scheduler, noise, resampling and preprocessing against diffusers and PyTorch
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licences and credits

- This code: Apache-2.0 ([LICENSE](LICENSE)).
- Marigold v1.1 models: by PRS-ETH (ETH Zürich), under the CreativeML Open RAIL++-M licence
  ([models/LICENSE-models.txt](models/LICENSE-models.txt)). Its use restrictions apply to the converted models and to
  anything built with them.
- TAESD decoder: by madebyollin, MIT.
- Sample photo: Viaceslav Kat, [Pexels licence](https://www.pexels.com/license/).

If you use Marigold in research, cite the authors:

```bibtex
@article{ke2025marigold,
  title   = {Marigold: Affordable Adaptation of Diffusion-Based Image Generators for Image Analysis},
  author  = {Ke, Bingxin and Qu, Kevin and Wang, Tianfu and Metzger, Nando and Huang, Shengyu and Li, Bo and Obukhov, Anton and Schindler, Konrad},
  journal = {arXiv preprint arXiv:2505.09358},
  year    = {2025}
}
```
