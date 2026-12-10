# Reference values for test/unit.test.mjs from diffusers' DDIMScheduler (Marigold v1.1 normals config) and
# PyTorch's bilinear antialias resize. usage: gen_unit_refs.py <out.json>
import sys, json, glob, os, numpy as np, torch
from diffusers import DDIMScheduler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jsgauss import gaussian
cfg = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--prs-eth--marigold-normals-v1-1/snapshots/*/scheduler'))[0]
s = DDIMScheduler.from_pretrained(cfg)
s.set_timesteps(4)
ac = s.alphas_cumprod.double().numpy()
x = torch.from_numpy(gaussian(16, 7)); v = torch.from_numpy(gaussian(16, 11))
step = s.step(v, int(s.timesteps[0]), x).prev_sample.numpy()
img = torch.from_numpy(np.arange(3 * 5 * 7, dtype=np.float32).reshape(1, 3, 5, 7) / 104)
aa = torch.nn.functional.interpolate(img, size=(3, 4), mode='bilinear', align_corners=False, antialias=True)[0].numpy()
bl = torch.nn.functional.interpolate(img, size=(8, 9), mode='bilinear', align_corners=False)[0].numpy()
json.dump({
    'config': {k: s.config[k] for k in ['prediction_type', 'rescale_betas_zero_snr', 'timestep_spacing', 'beta_schedule', 'beta_start', 'beta_end']},
    'timesteps': [int(t) for t in s.timesteps],
    'alphasCumprod': {str(i): float(ac[i]) for i in [0, 1, 100, 249, 499, 749, 998, 999]},
    'gaussian2024': [float(g) for g in gaussian(8, 2024)],
    'ddimStep': {'x': x.tolist(), 'v': v.tolist(), 't': int(s.timesteps[0]), 'out': step.tolist()},
    'resampleAA': {'in': [3, 5, 7], 'out': [3, 4], 'data': aa.reshape(-1).tolist()},
    'resampleBilinear': {'in': [3, 5, 7], 'out': [8, 9], 'data': bl.reshape(-1).tolist()},
}, open(sys.argv[1], 'w'), indent=1)
print('ok', s.config['prediction_type'], s.config['timestep_spacing'], list(s.timesteps))
