// The lighting fit on synthetic data with a known answer.
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {fitLighting, gaussian, linearToSrgb, shadingScale, shIrradianceBasis, srgbToLinear} from '../dist/marigold-webgpu.js'

// unit normals over the camera-facing hemisphere (z > 0), as a photo's visible surfaces
function hemisphere(n) {
    const g = gaussian(3 * n, 3), out = new Float32Array(3 * n)
    for (let i = 0; i < n; i++) {
        let x = g[3 * i], y = g[3 * i + 1], z = Math.abs(g[3 * i + 2]) + 0.05
        const l = Math.hypot(x, y, z); out.set([x / l, y / l, z / l], 3 * i)
    }
    return out
}

test('SH fit recovers the irradiance of known coefficients', () => {
    const N = 20000, normals = hemisphere(N), shading = new Float32Array(3 * N), B = new Float64Array(9)
    const sh = [[1.2, 1.1, 1.0], [0.1, 0.12, 0.2], [0.5, 0.45, 0.4], [-0.3, -0.25, -0.2], [0.05, 0.04, 0.03], [0.02, 0.0, -0.02], [0.08, 0.06, 0.05], [-0.04, -0.03, -0.02], [0.03, 0.02, 0.01]]
    for (let i = 0; i < N; i++) {
        shIrradianceBasis(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2], B)
        for (let c = 0; c < 3; c++) { let e = 0; for (let k = 0; k < 9; k++) e += sh[k][c] * B[k]; shading[3 * i + c] = e / Math.PI }
    }
    const fit = fitLighting(normals, shading, {step: 1, ridge: 1e-9})
    assert.ok(fit.error.sh < 1e-4, 'sh error ' + fit.error.sh)
    // the irradiance is reproduced on the hemisphere (coefficients of the hidden side can trade off, so compare the result)
    for (let i = 0; i < 100; i++) {
        shIrradianceBasis(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2], B)
        let e = 0; for (let k = 0; k < 9; k++) e += fit.sh[k][1] * B[k]
        assert.ok(Math.abs(e - Math.PI * shading[3 * i + 1]) < 1e-3)
    }
})

test('ambient + directional fit finds the light', () => {
    const N = 20000, normals = hemisphere(N), shading = new Float32Array(3 * N)
    const d = [0.5, 0.6, 0.62], dl = Math.hypot(...d), dir = d.map(v => v / dl), amb = [0.3, 0.32, 0.4], col = [2.0, 1.8, 1.5]
    for (let i = 0; i < N; i++) {
        const f = Math.max(0, normals[3 * i] * dir[0] + normals[3 * i + 1] * dir[1] + normals[3 * i + 2] * dir[2])
        for (let c = 0; c < 3; c++) shading[3 * i + c] = (amb[c] + col[c] * f) / Math.PI
    }
    const fit = fitLighting(normals, shading, {step: 1})
    const cos = fit.direction[0] * dir[0] + fit.direction[1] * dir[1] + fit.direction[2] * dir[2]
    assert.ok(cos > Math.cos(1 * Math.PI / 180), `direction off by ${(Math.acos(cos) * 180 / Math.PI).toFixed(1)}°`)
    for (let c = 0; c < 3; c++) assert.ok(Math.abs(fit.directional[c] - col[c]) / col[c] < 0.02, `color ${fit.directional} vs ${col}`)
    assert.ok(fit.error.directional < 0.01, 'directional error ' + fit.error.directional)
})

test('shading scale is the median photo / (albedo * shading)', () => {
    const N = 1000, albedo = new Float32Array(3 * N).fill(0.5), shading = new Float32Array(3 * N).fill(0.4), photo = new Uint8ClampedArray(4 * N)
    for (let i = 0; i < N; i++) { const v = Math.round(linearToSrgb(0.5 * 0.4 * 2.5) * 255); photo.set([v, v, v, 255], 4 * i) }
    for (let i = 0; i < 50; i++) photo.set([255, 255, 255, 255], 4 * i * 7) // highlights do not move it
    const k = shadingScale(photo, albedo, shading, 1)
    assert.ok(Math.abs(k - 2.5) < 0.05, 'k ' + k)
    assert.ok(Math.abs(srgbToLinear(linearToSrgb(0.3)) - 0.3) < 1e-9)
})
