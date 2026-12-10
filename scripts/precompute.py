# fp32 Marigold v1.1 maps for a photo (diffusers, CPU), saved as example textures at the photo's resolution:
#   albedo.png (sRGB), normals.png (camera space, x/y/z * 0.5 + 0.5), material.png (G roughness, B metallic, linear; R = 255),
#   depth.png (16-bit, affine-invariant, 0 near .. 65535 far). usage: precompute.py <photo> <outdir> [res] [seed]
import sys, os, numpy as np, torch
from PIL import Image
from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline, MarigoldDepthPipeline
from huggingface_hub import snapshot_download
photo, out = sys.argv[1], sys.argv[2]; res = int(sys.argv[3]) if len(sys.argv) > 3 else 768; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2024
os.makedirs(out, exist_ok=True); torch.set_num_threads(os.cpu_count())
PATS = ['*.json', '*.txt', 'tokenizer/*', 'unet/diffusion_pytorch_model.safetensors', 'vae/diffusion_pytorch_model.safetensors', 'text_encoder/model.safetensors']
im = Image.open(photo).convert('RGB')
def run(repo, C):
    p = C.from_pretrained(snapshot_download(repo, allow_patterns=PATS), torch_dtype=torch.float32); p.set_progress_bar_config(disable=True)
    with torch.no_grad(): return np.asarray(p(im, num_inference_steps=4, processing_resolution=res, match_input_resolution=True, generator=torch.Generator().manual_seed(seed), output_type='np').prediction)
u8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
n = run('prs-eth/marigold-normals-v1-1', MarigoldNormalsPipeline)[0]
Image.fromarray(u8(n * 0.5 + 0.5)).save(f'{out}/normals.png')
d = run('prs-eth/marigold-depth-v1-1', MarigoldDepthPipeline)[0][..., 0]
Image.fromarray((np.clip(d, 0, 1) * 65535 + 0.5).astype(np.uint16)).save(f'{out}/depth.png')
a = run('prs-eth/marigold-iid-appearance-v1-1', MarigoldIntrinsicsPipeline)  # [2, H, W, 3]: albedo, material (R rough, G metal)
Image.fromarray(u8(a[0])).save(f'{out}/albedo.png')
mat = np.stack([np.ones_like(a[1][..., 0]), a[1][..., 0], a[1][..., 1]], -1)
Image.fromarray(u8(mat)).save(f'{out}/material.png')
print('done', n.shape, d.shape, a.shape, 'depth range', d.min(), d.max(), 'rough', a[1][..., 0].mean(), 'metal', a[1][..., 1].mean())
