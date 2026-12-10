# fp32 reference outputs (fp32 ONNX on CPU ORT, exact to diffusers) with fixed noise, for the JS test of model set r2.
# Decoder output is raw; post like diffusers: clip, then normals normalise / depth channel-mean / else (x+1)/2.
import sys, os, json, numpy as np, torch, torch.nn.functional as F, onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from ddim import alphas_cumprod, timesteps, step
img_path, task, res, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
T = {'appearance': 2, 'normals': 1, 'depth': 1, 'lighting': 3}[task]
os.makedirs(outdir, exist_ok=True)
img = torch.from_numpy(np.asarray(Image.open(img_path).convert('RGB'))).permute(2, 0, 1)[None].float() / 255
H, W = img.shape[-2:]; nh, nw = H * res // max(H, W), W * res // max(H, W)
x = F.interpolate(img, (nh, nw), mode='bilinear', antialias=True)
x = F.pad(x, (0, -nw % 8, 0, -nh % 8), mode='replicate') * 2 - 1
h, w = x.shape[-2] // 8, x.shape[-1] // 8
noise = np.random.default_rng(11).standard_normal((1, 4 * T, h, w)).astype(np.float32)
noise.tofile(f'{outdir}/noise_{task}_{res}.bin'); x.numpy().astype(np.float32).tofile(f'{outdir}/pre_{res}.bin')
so = ort.SessionOptions(); so.log_severity_level = 3
S = lambda p: ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
enc, dec, un = S('onnx/vae_encoder.fp32.onnx'), S('onnx/raw/vae_decoder_raw.fp32.onnx'), S(f'onnx/mha/unet_{task}/unet.fp32.onnx')
lat = enc.run(None, {'image': x.numpy()})[0]
ac = alphas_cumprod(); xt = noise.astype(np.float64)
for t in timesteps(4):
    v = un.run(None, {'sample': np.concatenate([lat, xt.astype(np.float32)], 1), 'timestep': np.array([t], np.int64)})[0]
    xt = step(ac, v.astype(np.float64), int(t), xt, 4)
outs = []
for k in range(T):
    o = dec.run(None, {'latent': xt[:, 4 * k:4 * k + 4].astype(np.float32)})[0][0][:, :nh, :nw]
    if task == 'normals':
        o = np.clip(o, -1, 1); o = o / np.maximum(np.linalg.norm(o, axis=0, keepdims=True), 1e-6)
    elif task == 'depth': o = (np.clip(o.mean(0, keepdims=True), -1, 1) + 1) / 2
    else: o = (np.clip(o, -1, 1) + 1) / 2
    outs.append(o.transpose(1, 2, 0))
np.stack(outs).astype(np.float32).tofile(f'{outdir}/ref_{task}_{res}.bin')
print(json.dumps({'task': task, 'res': res, 'nh': nh, 'nw': nw, 'PH': x.shape[-2], 'PW': x.shape[-1], 'H': H, 'W': W}))
