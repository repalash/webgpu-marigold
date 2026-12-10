# fp32 CPU references for the bench page's seeded inputs (same as bench feeds()).
import sys, numpy as np, onnxruntime as ort
sys.path.insert(0, 'scripts'); from jsgauss import gaussian
so = ort.SessionOptions()
def go(path, kind, h, w, cin=8, t=499, seed=7, out=None):
    s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    if kind == 'dec': f = {'latent': gaussian(4 * h * w, seed).reshape(1, 4, h, w)}
    elif kind == 'enc': f = {'image': np.tanh(gaussian(3 * h * 8 * w * 8, seed)).astype(np.float32).reshape(1, 3, h * 8, w * 8)}
    else: f = {'sample': gaussian(cin * h * w, seed).reshape(1, cin, h, w), 'timestep': np.array([t], np.int64)}
    o = s.run(None, f)[0].astype(np.float32); o.tofile(out); print(out, o.shape, o.min(), o.max(), flush=True)
for hw in (96, 50):
    go('onnx/mha/vae_decoder.fp32.onnx', 'dec', hw, hw, out=f'bench_ref/dec_{hw}.bin')
    go('onnx/mha/vae_encoder.fp32.onnx', 'enc', hw, hw, out=f'bench_ref/enc_{hw}.bin')
    go('onnx/mha/unet_normals/unet.fp32.onnx', 'unet', hw, hw, out=f'bench_ref/unet_normals_{hw}.bin')
