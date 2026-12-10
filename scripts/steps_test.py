# Marigold v1.1 (fp32 CPU): outputs at 1/2/4 DDIM steps (same seed) and 4 steps with another seed, for comparison.
import sys, os, numpy as np, torch
from PIL import Image
from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline
from huggingface_hub import snapshot_download
task, img, res, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
os.makedirs(out, exist_ok=True); torch.set_num_threads(os.cpu_count())
PATS = ['*.json', '*.txt', 'tokenizer/*', 'unet/diffusion_pytorch_model.safetensors', 'vae/diffusion_pytorch_model.safetensors', 'text_encoder/model.safetensors']
repo, C = {'appearance': ('prs-eth/marigold-iid-appearance-v1-1', MarigoldIntrinsicsPipeline), 'normals': ('prs-eth/marigold-normals-v1-1', MarigoldNormalsPipeline)}[task]
p = C.from_pretrained(snapshot_download(repo, allow_patterns=PATS), torch_dtype=torch.float32); p.set_progress_bar_config(disable=True)
im = Image.open(img).convert('RGB'); R = {}
for name, steps, seed in (('s4', 4, 2024), ('s4b', 4, 7), ('s2', 2, 2024), ('s1', 1, 2024), ('s1b', 1, 7)):
    with torch.no_grad(): R[name] = np.asarray(p(im, num_inference_steps=steps, processing_resolution=res, match_input_resolution=False, generator=torch.Generator().manual_seed(seed), output_type='np').prediction)
    np.save(f'{out}/{task}_{name}.npy', R[name])
def psnr(a, b, rng): return 10 * np.log10(rng ** 2 / ((a - b) ** 2).mean())
rng = 2 if task == 'normals' else 1
for a, b in (('s4', 's4b'), ('s1', 's1b'), ('s4', 's2'), ('s4', 's1'), ('s4b', 's1')):
    x, y = R[a], R[b]
    if task == 'normals':
        ang = np.degrees(np.arccos((x * y).sum(-1).clip(-1, 1)))
        print(f'{a} vs {b}: PSNR {psnr(x, y, 2):.2f} dB, angle mean {ang.mean():.2f} deg p95 {np.percentile(ang, 95):.2f}')
    else:
        print(f'{a} vs {b}: ' + ', '.join(f'{nm} {psnr(x[i], y[i], 1):.2f}' for i, nm in enumerate(['albedo', 'material'])))
vis = (lambda x: ((x * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)) if task == 'normals' else (lambda x: (x * 255).clip(0, 255).astype(np.uint8))
rows = [np.concatenate([vis(R[k][i]) for k in ('s4', 's4b', 's2', 's1')], 1) for i in range(R['s4'].shape[0])]
Image.fromarray(np.concatenate(rows, 0)).save(f'{out}/{task}_steps.png')
