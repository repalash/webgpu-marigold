# Marigold v1.1, fp16 ONNX for onnxruntime-web (WebGPU)

Converted copies of the Marigold v1.1 diffusion models by PRS-ETH (Photogrammetry and Remote Sensing, ETH Zürich),
for running in the browser. Original weights and model cards:

- https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1  (albedo, roughness, metallicity)
- https://huggingface.co/prs-eth/marigold-normals-v1-1  (surface normals)
- https://huggingface.co/prs-eth/marigold-depth-v1-1  (affine-invariant depth)
- Paper: Ke et al., "Marigold: Affordable Adaptation of Diffusion-Based Image Generators for Image Analysis", arXiv 2505.09358
- Optional fast decoder: TAESD by madebyollin, https://huggingface.co/madebyollin/taesd (MIT)

License: CreativeML Open RAIL++-M for the Marigold models (see [LICENSE-models.txt](LICENSE-models.txt)). Its use restrictions (Attachment A) apply.

## Model set r2 (current): [`v1.1-fp16-r2.json`](https://files.threepipe.org/p/marigold-webgpu/models/v1.1-fp16-r2.json)

The index maps each model to its graph and weight shards on `https://files.threepipe.org/a/<sha8>/…` (immutable,
cached for a year). Index format: `{name, rev, decoderOutput: "raw", models: {<key>: {graph, graphSha256,
externalData: [{path, url, size, sha256}]}}}`; `path` is the external-data location the graph names, `url` where to fetch it.

| key | inputs -> output |
|---|---|
| `vae_encoder` | image [B,3,H,W] in [-1,1] (H, W multiples of 8) -> latent [B,4,H/8,W/8] = `latent_dist.mode() * 0.18215` |
| `vae_decoder` | latent [B,4,h,w] (scaled) -> image [B,3,8h,8w] = `decode(latent / 0.18215)`, raw (about [-1,1], not clipped) |
| `taesd_decoder` | same IO as `vae_decoder`; approximate (about 27 to 28 dB vs the full decoder), 14x faster |
| `unet_normals` | sample [B,8,h,w], timestep int64 [1] -> v-prediction [B,4,h,w] |
| `unet_depth` | sample [B,8,h,w], timestep int64 [1] -> v-prediction [B,4,h,w] |
| `unet_appearance` | sample [B,12,h,w], timestep int64 [1] -> v-prediction [B,8,h,w] (targets: albedo, material) |
| `unet_lighting` | sample [B,16,h,w], timestep int64 [1] -> v-prediction [B,12,h,w] (targets: albedo, shading, residual) |

Post-processing of the decoder output, as diffusers: clip to [-1,1], then normals: normalise; depth: mean of the 3
channels, then `(x+1)/2` (one channel); albedo and material: `(x+1)/2` (material = R roughness, G metallicity, linear;
albedo sRGB); lighting targets: `(x+1)/2`, all linear.

### What changed from the originals

- Exported from diffusers to ONNX (opset 17); weights and compute in float16, inputs and outputs in float32.
- Each UNet has the empty-prompt CLIP embedding (1x2x1024) folded in as a constant.
- UNet attention is exported as `com.microsoft.MultiHeadAttention` (unpacked Q, K, V), which onnxruntime's WebGPU EP
  runs with its flash-attention kernel. Its eager forward is the same SDPA call as diffusers (fp32 export: 142 dB vs the original).
- ORT transformer-optimizer fusions that the WebGPU EP implements: GroupNorm, SkipGroupNorm (channels-last),
  SkipLayerNormalization. Not used: BiasSplitGelu (its WebGPU fp16 shader does not compile in onnxruntime-web 1.31.1),
  NhwcConv and packed QKV (not implemented on WebGPU). The VAE keeps its plain attention (MHA with head size 512 was slower).
- Weights in shards of at most 80 MB.

### Measured (Chrome 157, Apple M4 Pro, onnxruntime-web 1.31.1, 768 px)

PSNR vs fp32 on the same inputs, and best-of-n time per call, against set r1 (plain export):

| model | r1 | r2 |
|---|---|---|
| UNet (one step) | 896 ms, 34.1 dB | 827 ms, 42.0 dB |
| VAE decoder | 1631 ms, 45.7 dB | 1427 ms, 45.7 dB |
| VAE encoder | 747 ms, 51.0 dB | 641 ms, 51.3 dB |
| TAESD decoder | | 102 ms |

Whole lighting task (4 steps, full decoder) against the fp32 diffusers-exact reference with the same noise: albedo
43.2 dB, shading 44.1 dB, residual 53.1 dB.

Scheduler: DDIM, v-prediction, zero-SNR rescaled betas (scaled_linear 0.00085 to 0.012), trailing spacing, 4 steps
(1 to 2 steps run, but lose detail).

## Set r1 (old): `vae_encoder.*`, `vae_decoder.*`, `unet_<task>/*` in https://files.threepipe.org/p/marigold-webgpu/models/

Plain export; `vae_decoder` returns `(clip(decode(latent / k), -1, 1) + 1) / 2`. Kept for older pages.
