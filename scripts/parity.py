# Compare diffusers (fp32 torch) vs our ONNX pipeline (same noise, same preprocessing) at processing resolution.
import sys, os, json, time, numpy as np, torch, torch.nn.functional as F, onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from ddim import alphas_cumprod, timesteps, step
from huggingface_hub import snapshot_download
from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline
PATS = ['*.json', '*.txt', 'tokenizer/*', 'unet/diffusion_pytorch_model.safetensors', 'vae/diffusion_pytorch_model.safetensors', 'text_encoder/model.safetensors']
CLS = {'appearance': ('prs-eth/marigold-iid-appearance-v1-1', MarigoldIntrinsicsPipeline), 'normals': ('prs-eth/marigold-normals-v1-1', MarigoldNormalsPipeline)}
def load(task):
    repo, C = CLS[task]; return C.from_pretrained(snapshot_download(repo, allow_patterns=PATS), torch_dtype=torch.float32)
img_path, task, variant, res = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])  # variant: fp32|fp16
torch.set_num_threads(os.cpu_count())
img = torch.from_numpy(np.asarray(Image.open(img_path).convert('RGB'))).permute(2, 0, 1)[None].float() / 255
H, W = img.shape[-2:]; nh, nw = H * res // max(H, W), W * res // max(H, W)
x = F.interpolate(img, (nh, nw), mode='bilinear', antialias=True)
ph, pw = -nh % 8, -nw % 8
x = F.pad(x, (0, pw, 0, ph), mode='replicate') * 2 - 1
p = load(task)
T = p.unet.config.out_channels // 4
h, w = x.shape[-2] // 8, x.shape[-1] // 8
noise = torch.from_numpy(np.random.default_rng(7).standard_normal((1, 4 * T, h, w)).astype(np.float32))
t0 = time.time()
ref = p(Image.open(img_path).convert('RGB'), num_inference_steps=4, processing_resolution=res, match_input_resolution=False, latents=noise.clone(), output_type='np').prediction  # [T,h,w,3]
t_ref = time.time() - t0
so = ort.SessionOptions(); so.log_severity_level = 3
def sess(path): return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
if variant == 'fp32': enc, dec, un = sess('onnx/vae_encoder.fp32.onnx'), sess('onnx/vae_decoder.fp32.onnx'), sess(f'onnx/unet_{task}/unet.fp32.onnx')
else: enc, dec, un = sess('web/vae_encoder.onnx'), sess('web/vae_decoder.onnx'), sess(f'web/unet_{task}/unet.onnx')
t0 = time.time()
lat = enc.run(None, {'image': x.numpy()})[0]
ac = alphas_cumprod(); xt = noise.numpy().astype(np.float64)
for t in timesteps(4):
    v = un.run(None, {'sample': np.concatenate([lat, xt.astype(np.float32)], 1), 'timestep': np.array([t], np.int64)})[0]
    xt = step(ac, v.astype(np.float64), int(t), xt, 4)
outs = []
for k in range(T):
    o = dec.run(None, {'latent': xt[:, 4 * k:4 * k + 4].astype(np.float32)})[0][0]  # 3xHxW in [0,1]
    o = o[:, :nh, :nw].transpose(1, 2, 0)
    if task in ('normals',):
        o = o * 2 - 1; o = o / np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-6)
    outs.append(o)
t_ort = time.time() - t0
mine = np.stack(outs)
rng = 2.0 if task == 'normals' else 1.0
mse = ((mine - ref) ** 2).mean(axis=(1, 2, 3))
print(json.dumps({'task': task, 'variant': variant, 'res': res, 'shape': list(ref.shape), 'psnr_db': [round(float(10 * np.log10(rng ** 2 / max(m, 1e-12))), 2) for m in mse],
                  'max_abs': [round(float(np.abs(mine[i] - ref[i]).max()), 4) for i in range(T)], 't_ref': round(t_ref, 1), 't_ort': round(t_ort, 1)}))
np.save(f'parity_{task}_{variant}_{res}.npy', np.stack([ref, mine]).astype(np.float16))
