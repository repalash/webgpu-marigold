# Port of diffusers DDIMScheduler for Marigold v1.1: scaled_linear betas, rescale_betas_zero_snr, trailing spacing, v_prediction, eta=0.
import numpy as np
def alphas_cumprod(T=1000, b0=0.00085, b1=0.012):
    betas = np.linspace(b0 ** 0.5, b1 ** 0.5, T, dtype=np.float64) ** 2
    betas = betas.astype(np.float32).astype(np.float64)  # diffusers builds betas in float32
    ab_sqrt = np.sqrt(np.cumprod(1 - betas))
    a0, aT = ab_sqrt[0], ab_sqrt[-1]
    ab_sqrt = (ab_sqrt - aT) * a0 / (a0 - aT)
    ab = ab_sqrt ** 2
    alphas = np.concatenate([ab[:1], ab[1:] / ab[:-1]])
    return np.cumprod(alphas)
def timesteps(n, T=1000):
    return (np.round(np.arange(T, 0, -T / n)) - 1).astype(np.int64)
def step(ac, v, t, x, n, T=1000):
    prev = t - T // n
    a_t = ac[t]; a_p = ac[prev] if prev >= 0 else ac[0]
    x0 = np.sqrt(a_t) * x - np.sqrt(1 - a_t) * v
    eps = np.sqrt(a_t) * v + np.sqrt(1 - a_t) * x
    return np.sqrt(a_p) * x0 + np.sqrt(1 - a_p) * eps
