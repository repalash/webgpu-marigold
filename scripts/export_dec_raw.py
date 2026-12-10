# Decoders with raw output (no clamp, no affine): SD VAE decoder (diffusers attention, as export.py) and TAESD.
# Output 'image' = vae.decode(latent / k), about [-1, 1]; the JS does the per-task clip / mean / affine like diffusers.
import sys, os, torch
from diffusers import AutoencoderKL, AutoencoderTiny
from huggingface_hub import snapshot_download
out = sys.argv[1]
vae = AutoencoderKL.from_pretrained(snapshot_download('prs-eth/marigold-normals-v1-1', allow_patterns=['vae/*']), subfolder='vae', torch_dtype=torch.float32).eval()
tiny = AutoencoderTiny.from_pretrained(snapshot_download('madebyollin/taesd'), torch_dtype=torch.float32).eval()
class Dec(torch.nn.Module):
    def __init__(s, v): super().__init__(); s.v = v; s.k = v.config.scaling_factor
    def forward(s, latent): return s.v.decode(latent / s.k, return_dict=False)[0]
class Tiny(torch.nn.Module):
    def __init__(s, t): super().__init__(); s.t = t
    def forward(s, latent): return s.t.decode(latent, return_dict=False)[0]  # takes the scaled latent (scaling_factor 1.0)
dyn = {'latent': {0: 'b', 2: 'h', 3: 'w'}, 'image': {0: 'b', 2: 'H', 3: 'W'}}
with torch.no_grad():
    torch.onnx.export(Dec(vae), (torch.randn(1, 4, 8, 8),), f'{out}/vae_decoder_raw.fp32.onnx', input_names=['latent'], output_names=['image'], dynamic_axes=dyn, opset_version=17, dynamo=False)
    torch.onnx.export(Tiny(tiny), (torch.randn(1, 4, 18, 22),), f'{out}/taesd_decoder_raw.fp32.onnx', input_names=['latent'], output_names=['image'], dynamic_axes=dyn, opset_version=17, dynamo=False)
print('ok')
