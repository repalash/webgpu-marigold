# How much does the fp32 output change with only the noise seed? (yardstick for fp16 differences)
import sys, os, numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__))
from ddim import alphas_cumprod, timesteps, step
task, pre, PH, PW, nh, nw = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7])
T = {'normals': 1, 'appearance': 2}[task]
so = ort.SessionOptions(); so.log_severity_level = 3
S = lambda p: ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
enc, dec, un = S('onnx/vae_encoder.fp32.onnx'), S('onnx/vae_decoder.fp32.onnx'), S(f'onnx/unet_{task}/unet.fp32.onnx')
x = np.fromfile(pre, np.float32).reshape(1, 3, PH, PW); lat = enc.run(None, {'image': x})[0]; ac = alphas_cumprod()
def run(seed):
    xt = np.random.default_rng(seed).standard_normal((1, 4 * T) + lat.shape[2:])
    for t in timesteps(4):
        v = un.run(None, {'sample': np.concatenate([lat, xt.astype(np.float32)], 1), 'timestep': np.array([t], np.int64)})[0]; xt = step(ac, v.astype(np.float64), int(t), xt, 4)
    outs = []
    for k in range(T):
        o = dec.run(None, {'latent': xt[:, 4 * k:4 * k + 4].astype(np.float32)})[0][0][:, :nh, :nw]
        if task == 'normals': o = o * 2 - 1; o /= np.maximum(np.linalg.norm(o, axis=0, keepdims=True), 1e-6)
        outs.append(o)
    return np.stack(outs)
a, b, c = run(1), run(2), run(3)
rng = 2 if task == 'normals' else 1
P = lambda u, v: [round(float(10 * np.log10(rng ** 2 / ((u[k] - v[k]) ** 2).mean())), 2) for k in range(T)]
M = lambda u, v: [round(float(np.abs(u[k] - v[k]).max()), 3) for k in range(T)]
print(task, 'seed1 vs seed2 psnr', P(a, b), 'max', M(a, b), '| seed1 vs seed3', P(a, c), 'max', M(a, c))
