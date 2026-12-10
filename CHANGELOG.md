# Changelog

## 0.2.0

- Task `lighting` (Marigold IID-Lighting v1.1): linear albedo, shading and residual. Its fp16 UNet is in model set r2
  (43 to 53 dB PSNR against fp32 in Chrome on WebGPU).
- Lighting helpers: `shadingScale`, `fitLighting` (SH light probe and ambient + main light), `shIrradianceBasis`,
  `srgbToLinear`, `linearToSrgb`; `resample` is exported.
- Test page: lighting case.

## 0.1.0

- First release: Marigold v1.1 depth, normals and appearance (albedo, roughness, metallic) with onnxruntime-web on WebGPU.
- Model set r2 (fp16, fused MultiHeadAttention and GroupNorm), optional TAESD decoder.
- Demo, test (parity with fp32 diffusers) and bench pages; Python scripts to build the models.
