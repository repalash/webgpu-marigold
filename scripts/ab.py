# Compare two ONNX models of the same IO on CPU ORT with fixed inputs: PSNR (peak = data range of A) and max abs diff.
# usage: ab.py <a.onnx> <b.onnx> <kind: enc|dec|unet> [cin] [h] [w]
import sys, time, numpy as np, onnxruntime as ort
a, b, kind = sys.argv[1:4]
cin = int(sys.argv[4]) if len(sys.argv) > 4 else 8
h = int(sys.argv[5]) if len(sys.argv) > 5 else 48
w = int(sys.argv[6]) if len(sys.argv) > 6 else 40
rng = np.random.default_rng(0)
if kind == 'enc': feeds = {'image': rng.uniform(-1, 1, (1, 3, h * 8, w * 8)).astype(np.float32)}
elif kind == 'dec': feeds = {'latent': rng.standard_normal((1, 4, h, w)).astype(np.float32)}
else: feeds = {'sample': rng.standard_normal((1, cin, h, w)).astype(np.float32), 'timestep': np.array([499], np.int64)}
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
outs = []
for p in (a, b):
    s = ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
    t = time.time(); o = s.run(None, feeds)[0]; outs.append(o)
    print(p, o.shape, f'{time.time() - t:.2f}s', flush=True)
x, y = outs
rng_ = float(x.max() - x.min()); mse = float(((x - y) ** 2).mean())
print(f'PSNR {10 * np.log10(rng_ ** 2 / max(mse, 1e-30)):.2f} dB  max {np.abs(x - y).max():.3g}  range {rng_:.3g}')
