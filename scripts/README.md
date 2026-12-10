# Scripts: building the model set

Python (`pip install -r requirements.txt`; CPU torch is enough, about 32 GB of RAM for the UNet steps).
The task names are `normals`, `depth`, `appearance`. Model set r2 was built as:

```bash
# 1. fp32 ONNX from diffusers. UNets with attention as com.microsoft MultiHeadAttention (flash kernel on WebGPU)
python export_mha.py onnx/mha normals depth appearance
# the VAE keeps its plain attention (MHA with head size 512 was slower): the encoder from the plain export
python export.py onnx/plain normals
# decoders with raw output: the SD VAE decoder and TAESD
python export_dec_raw.py onnx/raw

# 2. (fuse.py writes next to its source) ORT fusions the WebGPU EP runs (GroupNorm, SkipGroupNorm, SkipLayerNorm); attention is already MHA (noattn),
#    BiasSplitGelu is left out (its fp16 WebGPU shader does not compile in onnxruntime-web 1.31.1)
python fuse.py onnx/mha/unet_normals/unet.fp32.onnx onnx/mha/unet_normals/unet.fused.onnx unet noattn,nobsg
python fuse.py onnx/plain/vae_encoder.fp32.onnx onnx/plain/vae_encoder.fused.onnx vae noattn
python fuse.py onnx/raw/vae_decoder_raw.fp32.onnx onnx/raw/vae_decoder.fused.onnx vae noattn

# 3. fp16 weights and compute, fp32 IO, weights in shards of 80 MB: set/<key>/<key>.onnx, .data shards, <key>.json
python fp16.py onnx/mha/unet_normals/unet.fused.onnx set/unet_normals unet_normals 80

# 4. upload to threepipe cloud a/ (immutable) and write the set index
python upload_a.py set v1.1-f16r2 set/models.json
```

Checks:

| script | |
|---|---|
| `ab.py` | PSNR of two ONNX models with the same IO on fixed inputs (a fused or fp16 model against fp32) |
| `parity.py` | diffusers fp32 against the ONNX pipeline, same noise and preprocessing |
| `ddim.py`, `jsgauss.py` | Python ports of the module's DDIM step and seeded noise (to make references with the same noise) |
| `gen_ref32.py` | fp32 references with fixed noise for `pages/test` (uploaded to `test/data/r2/`) |
| `bench_ref.py` | fp32 references for the inputs of `pages/bench` |
| `seedvar.py` | how much the output moves with the seed alone (the yardstick for fp16 differences) |
| `steps_test.py` | outputs at 1, 2 and 4 DDIM steps |
| `taesd_test.py` | the full VAE decoder against TAESD on real prediction latents |
| `precompute.py` | fp32 maps of a photo as textures (the sample maps of the threepipe example) |

Older: `export.py` (plain attention, model set r1), `export_taesd.py` (TAESD with [0, 1] output, r1), `gen_ref.py` (r1 references).

Uploads need `TP_CLOUD_KEY` in `~/.config/threepipe-cloud/.env`: `upload.py` (files under `p/`), `upload_a.py` (a model set to `a/`),
`upload_files_a.py` (loose files to `a/`), `upload_lib.py` (the module and pages; `npm run upload`).
