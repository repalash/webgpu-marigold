// Unit tests of the parts that run on the CPU, against diffusers / PyTorch values (test/refs.json, from
// scripts/gen_unit_refs.py). Run with `npm test` (builds first). The models are tested in the browser: pages/test.
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {alphasCumprod, ddimStep, ddimTimesteps, gaussian, MARIGOLD_TASKS, preprocess, resample} from '../dist/marigold-webgpu.js'

const refs = JSON.parse(readFileSync(new URL('./refs.json', import.meta.url), 'utf8'))
const close = (a, b, tol, what) => {
    assert.equal(a.length, b.length, what + ': length')
    for (let i = 0; i < a.length; i++) assert.ok(Math.abs(a[i] - b[i]) <= tol, `${what}[${i}]: ${a[i]} vs ${b[i]}`)
}

test('DDIM timesteps (trailing, 4 steps) match diffusers', () => {
    assert.deepEqual(ddimTimesteps(4), refs.timesteps)
})

test('alphas_cumprod (scaled_linear, zero-SNR rescale) match diffusers', () => {
    const ac = alphasCumprod()
    for (const [i, v] of Object.entries(refs.alphasCumprod)) assert.ok(Math.abs(ac[+i] - v) < 1e-6, `ac[${i}] ${ac[+i]} vs ${v}`)
})

test('one DDIM step (v-prediction, eta 0) matches diffusers', () => {
    const {x, v, t, out} = refs.ddimStep
    close(ddimStep(alphasCumprod(), v, t, Float32Array.from(x), 4), out, 1e-5, 'prev_sample')
})

test('seeded gaussian noise is deterministic (same as scripts/jsgauss.py)', () => {
    close(gaussian(8, 2024), refs.gaussian2024, 1e-7, 'gaussian')
    close(gaussian(1001, 5), gaussian(1001, 5), 0, 'repeat')
})

test('resample matches torch bilinear (antialias and plain)', () => {
    const [C, H, W] = refs.resampleAA.in
    const img = Float32Array.from({length: C * H * W}, (_, i) => i / 104)
    close(resample(img, C, H, W, ...refs.resampleAA.out, true), refs.resampleAA.data, 1e-5, 'antialias')
    close(resample(img, C, H, W, ...refs.resampleBilinear.out, false), refs.resampleBilinear.data, 1e-5, 'bilinear')
})

test('preprocess: long edge to the resolution, replicate pad to a multiple of 8, [-1, 1]', () => {
    const W = 300, H = 200, rgba = new Uint8ClampedArray(W * H * 4).fill(255)
    const p = preprocess(rgba, W, H, 100)
    assert.deepEqual([p.nw, p.nh, p.PW, p.PH], [100, 66, 104, 72])
    assert.equal(p.data.length, 3 * 72 * 104)
    close(p.data.subarray(0, 50), new Float32Array(50).fill(1), 1e-6, 'white')
})

test('tasks: UNet input channels follow the targets', () => {
    assert.equal(MARIGOLD_TASKS.normals.targets.length, 1)
    assert.equal(MARIGOLD_TASKS.depth.targets.length, 1)
    assert.equal(MARIGOLD_TASKS.appearance.targets.length, 2)
})
