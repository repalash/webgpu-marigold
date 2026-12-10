# Exact port of marigold-webgpu.js gaussian(n, seed): mulberry32 + Box-Muller, float64 math, stored as float32.
import numpy as np, math
def gaussian(n, seed=2024):
    s = seed & 0xFFFFFFFF
    M = 0xFFFFFFFF
    def imul(a, b): return ((a & M) * (b & M)) & M
    def rnd():
        nonlocal s
        s = (s + 0x6D2B79F5) & M
        t = s
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & M
        return ((t ^ (t >> 14)) & M) / 4294967296
    out = np.empty(n, np.float32)
    for i in range(0, n, 2):
        u = max(rnd(), 1e-12); r = math.sqrt(-2 * math.log(u)); a = 2 * math.pi * rnd()
        out[i] = r * math.cos(a)
        if i + 1 < n: out[i + 1] = r * math.sin(a)
    return out
