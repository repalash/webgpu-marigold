# Decode real Marigold prediction latents with the full SD VAE and with TAESD (madebyollin/taesd), compare outputs.
# usage: taesd_test.py <task normals|appearance> <image> <res> <outdir>
import sys, os, numpy as np, torch
from PIL import Image
from diffusers import AutoencoderTiny
sys.argv, args = sys.argv[:1], sys.argv[1:]
task, img, res, out = args[0], args[1], int(args[2]), args[3]
os.makedirs(out, exist_ok=True)
torch.set_num_threads(os.cpu_count())
from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline
from huggingface_hub import snapshot_download
PATS = ['*.json', '*.txt', 'tokenizer/*', 'unet/diffusion_pytorch_model.safetensors', 'vae/diffusion_pytorch_model.safetensors', 'text_encoder/model.safetensors']
repo, C = {'appearance': ('prs-eth/marigold-iid-appearance-v1-1', MarigoldIntrinsicsPipeline), 'normals': ('prs-eth/marigold-normals-v1-1', MarigoldNormalsPipeline)}[task]
p = C.from_pretrained(snapshot_download(repo, allow_patterns=PATS), torch_dtype=torch.float32)
im = Image.open(img).convert('RGB')
with torch.no_grad():
    r = p(im, num_inference_steps=4, processing_resolution=res, match_input_resolution=False, generator=torch.Generator().manual_seed(2024), output_latent=True)
    lat = r.latent.reshape(-1, 4, *r.latent.shape[-2:])  # [T, 4, h, w] scaled latents (targets stacked in channels)
    full = p.vae.decode(lat / p.vae.config.scaling_factor).sample.clamp(-1, 1)
    tiny = AutoencoderTiny.from_pretrained(snapshot_download('madebyollin/taesd'), torch_dtype=torch.float32)
    td = tiny.decode(lat).sample.clamp(-1, 1)
print('latent', tuple(lat.shape), 'decoded', tuple(full.shape))
f = (full.numpy() + 1) / 2; t = (td.numpy() + 1) / 2
for k in range(f.shape[0]):
    a, b = f[k], t[k]
    if task == 'normals':
        a = a * 2 - 1; b = b * 2 - 1
        a /= np.linalg.norm(a, axis=0, keepdims=True).clip(1e-6); b /= np.linalg.norm(b, axis=0, keepdims=True).clip(1e-6)
        ang = np.degrees(np.arccos((a * b).sum(0).clip(-1, 1)))
        print(f'normals: PSNR {10*np.log10(4/((a-b)**2).mean()):.2f} dB (range 2), angle mean {ang.mean():.2f} deg, p95 {np.percentile(ang,95):.2f}, max {ang.max():.1f}')
        vis = lambda x: ((x * 0.5 + 0.5).transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
    else:
        for c, nm in ([(slice(0, 3), 'albedo')] if k == 0 else [(0, 'roughness'), (1, 'metallic')]):
            print(f'{nm}: PSNR {10*np.log10(1/((a[c]-b[c])**2).mean()):.2f} dB, mean abs {np.abs(a[c]-b[c]).mean():.4f}, max {np.abs(a[c]-b[c]).max():.3f}')
        vis = lambda x: (x.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(np.concatenate([vis(a), vis(b)], 1)).save(f'{out}/{task}_{k}_full_vs_taesd.png')
np.save(f'{out}/{task}_latent.npy', lat.numpy())
