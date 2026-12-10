// Marigold v1.1 (PRS-ETH) in the browser with onnxruntime-web on WebGPU: photo -> normals, depth, albedo, roughness, metallic.
// Mirrors diffusers' MarigoldNormalsPipeline / MarigoldDepthPipeline / MarigoldIntrinsicsPipeline (ensemble_size 1):
//   resize the long edge to `resolution` (bilinear, antialias) -> replicate pad to a multiple of 8 -> VAE encode (mode * scale)
//   -> DDIM (v-prediction, zero-SNR, trailing timesteps), the empty-prompt embedding is folded into each UNet
//   -> VAE decode per target (raw) -> clip / normalise / channel mean like diffusers -> unpad -> bilinear resize to the input.
// The models (fp16 ONNX, fused attention and GroupNorm for the WebGPU EP) are listed in a set index (models.json) on threepipe
// cloud; how they were made and measured: https://files.threepipe.org/p/marigold-webgpu/models/README.md

// It only needs onnxruntime-web (1.31+, the WebGPU build `onnxruntime-web/webgpu`), passed in as `ort`.
// Source: https://github.com/repalash/webgpu-marigold
/* eslint-disable @typescript-eslint/no-explicit-any */

export type MarigoldTask = 'normals' | 'depth' | 'appearance' | 'lighting'
type TargetSpace = 'normals' | 'depth' | 'srgb' | 'linear' | 'stack'
interface Target {name: string, space: TargetSpace, sub?: (string | null)[]}

export const MARIGOLD_TASKS: Record<MarigoldTask, {unet: string, targets: Target[]}> = {
    normals: {unet: 'unet_normals', targets: [{name: 'normals', space: 'normals'}]},
    depth: {unet: 'unet_depth', targets: [{name: 'depth', space: 'depth'}]},
    appearance: {unet: 'unet_appearance', targets: [
        {name: 'albedo', space: 'srgb'},
        {name: 'material', space: 'stack', sub: ['roughness', 'metallic', null]},
    ]},
    // photo (linear) ~ albedo * shading + residual; shading and residual are up to a scale (see shadingScale)
    lighting: {unet: 'unet_lighting', targets: [
        {name: 'albedo', space: 'linear'},
        {name: 'shading', space: 'linear'},
        {name: 'residual', space: 'linear'},
    ]},
}

export const MARIGOLD_MODELS = 'https://files.threepipe.org/p/marigold-webgpu/models/v1.1-fp16-r2.json'

export interface MarigoldResult {
    width: number
    height: number
    /**
     * Rows top to bottom. normals, albedo, shading, residual: H*W*3 interleaved; depth (0 near .. 1 far, affine-invariant),
     * roughness, metallic: H*W. albedo is sRGB from 'appearance' and linear from 'lighting'.
     */
    maps: Record<string, Float32Array>
    /** ms spent in each stage: pre, encode, unet, decode */
    timings: Record<string, number>
}

// ---------- DDIM (port of diffusers DDIMScheduler for this config) ----------
export function alphasCumprod(T = 1000, b0 = 0.00085, b1 = 0.012): Float64Array {
    const s0 = Math.sqrt(b0), s1 = Math.sqrt(b1), abs = new Float64Array(T)
    let cp = 1
    for (let i = 0; i < T; i++) {
        const beta = Math.fround((s0 + (s1 - s0) * i / (T - 1)) ** 2) // diffusers builds the betas in float32
        cp *= 1 - beta; abs[i] = Math.sqrt(cp)
    }
    // rescale_betas_zero_snr
    const a0 = abs[0], aT = abs[T - 1], ab = new Float64Array(T)
    for (let i = 0; i < T; i++) { const v = (abs[i] - aT) * a0 / (a0 - aT); ab[i] = v * v }
    const ac = new Float64Array(T); ac[0] = ab[0]
    for (let i = 1; i < T; i++) ac[i] = ac[i - 1] * (ab[i] / ab[i - 1])
    return ac
}
export const ddimTimesteps = (n: number, T = 1000) => Array.from({length: n}, (_, i) => Math.round(T - i * T / n) - 1)
export function ddimStep(ac: Float64Array, v: ArrayLike<number>, t: number, x: Float32Array, n: number, T = 1000) {
    const prev = t - Math.floor(T / n)
    const at = ac[t], ap = prev >= 0 ? ac[prev] : ac[0]
    const sa = Math.sqrt(at), sb = Math.sqrt(1 - at), pa = Math.sqrt(ap), pb = Math.sqrt(1 - ap)
    const out = new Float32Array(x.length)
    for (let i = 0; i < x.length; i++) {
        const x0 = sa * x[i] - sb * v[i], eps = sa * v[i] + sb * x[i]
        out[i] = pa * x0 + pb * eps
    }
    return out
}

// ---------- seeded gaussian noise (mulberry32 + Box-Muller) ----------
export function gaussian(n: number, seed = 2024) {
    let s = seed >>> 0
    const rnd = () => {
        s = s + 0x6D2B79F5 >>> 0; let t = s
        t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61)
        return ((t ^ t >>> 14) >>> 0) / 4294967296
    }
    const out = new Float32Array(n)
    for (let i = 0; i < n; i += 2) {
        const u = Math.max(rnd(), 1e-12), r = Math.sqrt(-2 * Math.log(u)), a = 2 * Math.PI * rnd()
        out[i] = r * Math.cos(a); if (i + 1 < n) out[i + 1] = r * Math.sin(a)
    }
    return out
}

// ---------- resampling, planar CHW float32 ----------
// PyTorch F.interpolate(mode='bilinear', align_corners=False, antialias=True) weights (the same as PIL's).
function aaWeights(inSize: number, outSize: number) {
    const scale = inSize / outSize, support = scale >= 1 ? scale : 1, inv = scale >= 1 ? 1 / scale : 1
    const idx: number[] = [], w: number[][] = []
    for (let i = 0; i < outSize; i++) {
        const c = scale * (i + 0.5)
        const xmin = Math.max(Math.trunc(c - support + 0.5), 0), xmax = Math.min(Math.trunc(c + support + 0.5), inSize)
        const ws: number[] = []; let sum = 0
        for (let j = xmin; j < xmax; j++) { const v = Math.max(0, 1 - Math.abs((j - c + 0.5) * inv)); ws.push(v); sum += v }
        idx.push(xmin); w.push(ws.map(v => sum ? v / sum : 0))
    }
    return {idx, w}
}
// PyTorch bilinear, align_corners=False, no antialias.
function bilWeights(inSize: number, outSize: number) {
    const scale = inSize / outSize, idx: number[] = [], w: number[][] = []
    for (let i = 0; i < outSize; i++) {
        const src = Math.max(scale * (i + 0.5) - 0.5, 0), i0 = Math.min(Math.floor(src), inSize - 1), i1 = Math.min(i0 + 1, inSize - 1), l = src - i0
        idx.push(i0); w.push(i1 === i0 ? [1] : [1 - l, l])
    }
    return {idx, w}
}
/** Resizes planar float images (C x H x W) like PyTorch's bilinear `interpolate` (align_corners false), with `aa` its antialias option. */
export function resample(src: Float32Array, C: number, H: number, W: number, OH: number, OW: number, aa: boolean) {
    const fx = (aa ? aaWeights : bilWeights)(W, OW), fy = (aa ? aaWeights : bilWeights)(H, OH)
    const tmp = new Float32Array(C * H * OW), out = new Float32Array(C * OH * OW)
    for (let c = 0; c < C; c++) for (let y = 0; y < H; y++) {
        const row = c * H * W + y * W, orow = c * H * OW + y * OW
        for (let x = 0; x < OW; x++) {
            const ws = fx.w[x], i0 = fx.idx[x]; let s = 0
            for (let k = 0; k < ws.length; k++) s += ws[k] * src[row + i0 + k]
            tmp[orow + x] = s
        }
    }
    for (let c = 0; c < C; c++) for (let y = 0; y < OH; y++) {
        const ws = fy.w[y], i0 = fy.idx[y], orow = c * OH * OW + y * OW
        for (let x = 0; x < OW; x++) {
            let s = 0
            for (let k = 0; k < ws.length; k++) s += ws[k] * tmp[c * H * OW + (i0 + k) * OW + x]
            out[orow + x] = s
        }
    }
    return out
}

/** RGBA bytes (rows top to bottom) -> the VAE input: planar [-1, 1], long edge resized to `res`, replicate padded to a multiple of 8. */
export function preprocess(rgba: ArrayLike<number>, W: number, H: number, res: number) {
    const n = W * H, chw = new Float32Array(3 * n)
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) chw[c * n + i] = rgba[4 * i + c] / 255
    const m = Math.max(W, H), nh = Math.floor(H * res / m), nw = Math.floor(W * res / m)
    const r = resample(chw, 3, H, W, nh, nw, true)
    const PH = nh + (8 - nh % 8) % 8, PW = nw + (8 - nw % 8) % 8
    const out = new Float32Array(3 * PH * PW)
    for (let c = 0; c < 3; c++) for (let y = 0; y < PH; y++) {
        const sy = Math.min(y, nh - 1)
        for (let x = 0; x < PW; x++) out[c * PH * PW + y * PW + x] = r[c * nh * nw + sy * nw + Math.min(x, nw - 1)] * 2 - 1
    }
    return {data: out, nh, nw, PH, PW}
}

const clip1 = (v: number) => v < -1 ? -1 : v > 1 ? 1 : v
function normalizeNormals(chw: Float32Array, n: number) {
    for (let i = 0; i < n; i++) {
        const a = chw[i], b = chw[n + i], c = chw[2 * n + i], l = Math.max(Math.hypot(a, b, c), 1e-6)
        chw[i] = a / l; chw[n + i] = b / l; chw[2 * n + i] = c / l
    }
}

// ---------- model loading ----------
// The Cache API is missing on http, and reading `caches` throws in sandboxed (opaque-origin) documents.
async function openCache(name: string | null) {
    if (!name) return null
    try { return await globalThis.caches.open(name) } catch (e) { return null }
}
async function fetchBytes(url: string, onBytes: ((n: number, cached: boolean) => void) | null, cache: Cache | null) {
    let res = cache ? await cache.match(url).catch(() => undefined) : undefined
    const cached = !!res
    if (!res) {
        res = await fetch(url)
        if (!res.ok) throw new Error(`${res.status} ${url}`)
        if (cache) await cache.put(url, res.clone()).catch(() => undefined) // quota or opaque origin
    }
    const reader = res.body!.getReader(), parts: Uint8Array[] = []
    let got = 0
    for (;;) {
        const {done, value} = await reader.read(); if (done) break
        parts.push(value); got += value.length; onBytes?.(value.length, cached)
    }
    const out = new Uint8Array(got); let o = 0
    for (const p of parts) { out.set(p, o); o += p.length }
    return out
}

export interface MarigoldProgress {key: string, loaded: number, total: number, cached: boolean}

export interface MarigoldWebOptions {
    /** the onnxruntime-web module (`onnxruntime-web/webgpu`) */
    ort: any
    /** URL of the model set index (models.json). Default {@link MARIGOLD_MODELS} */
    models?: string
    /** Cache API store for the model files (about 1.9 GB per task); null to not cache. Not available on http or in sandboxed pages */
    cacheName?: string | null
    /** onnxruntime execution provider. Default 'webgpu' ('wasm' runs, very slowly) */
    provider?: string
    /** onnxruntime graph optimization level. Default 'all' */
    optimization?: string
}

export interface MarigoldPredictOptions {
    task?: MarigoldTask
    /** DDIM steps; 4 is the model default (1 to 2 run, but lose detail) */
    steps?: number
    /** processing resolution of the long edge; 768 is the model default */
    resolution?: number
    /** seed of the initial noise */
    seed?: number
    /** the initial noise instead of the seed: targets x 4 x h/8 x w/8 of the padded input (for tests against a reference) */
    noise?: Float32Array | null
    /** resize the maps to the input size (default), else they are at the processing resolution */
    matchInputResolution?: boolean
    /** 'full' (the SD VAE) or 'tiny' (TAESD: about 14x faster decode, approximate); load the same one */
    decoder?: 'full' | 'tiny'
    onStep?: (i: number, n: number) => void
}

export class MarigoldWeb {
    readonly ort: any
    readonly models: string
    readonly cacheName: string | null
    readonly provider: string
    readonly optimization: string
    sessions: Record<string, any> = {}
    private _ac = alphasCumprod()
    private _index: any = null

    constructor({ort, models = MARIGOLD_MODELS, cacheName = 'marigold-v1.1-fp16', provider = 'webgpu', optimization = 'all'}: MarigoldWebOptions) {
        this.ort = ort
        this.models = models
        this.cacheName = cacheName
        this.provider = provider
        this.optimization = optimization
    }

    /** WebGPU with fp16 shaders is required (the UNets are fp16). */
    static async isSupported() {
        const gpu = (navigator as any).gpu
        const adapter = gpu ? await gpu.requestAdapter().catch(() => null) : null
        return !!adapter?.features.has('shader-f16')
    }

    /** The model set index: {name, rev, decoderOutput: 'raw', models: {key: {graph, graphSha256, externalData: [{path, url, size, sha256}]}}} */
    async index() {
        if (this._index) return this._index
        const r = await fetch(this.models)
        if (!r.ok) throw new Error(`${r.status} ${this.models}`)
        const idx = await r.json()
        if (idx.decoderOutput !== 'raw') throw new Error('unsupported model set ' + (idx.name || this.models))
        return this._index = idx
    }

    /** Download size in bytes of what {@link load} fetches for a task (not counting what is loaded already). */
    async downloadSize(task: MarigoldTask, decoder: 'full' | 'tiny' = 'full') {
        const idx = await this.index()
        return ['vae_encoder', decoder === 'tiny' ? 'taesd_decoder' : 'vae_decoder', MARIGOLD_TASKS[task].unet]
            .filter(k => !this.sessions[k])
            .reduce((a, k) => a + idx.models[k].externalData.reduce((b: number, d: any) => b + d.size, 0), 0)
    }

    private async _session(key: string, onProgress?: (p: MarigoldProgress) => void) {
        if (this.sessions[key]) return this.sessions[key]
        const m = (await this.index()).models[key]
        if (!m) throw new Error('model set has no ' + key)
        const cache = await openCache(this.cacheName), rel = (u: string) => new URL(u, this.models).href
        const total = m.externalData.reduce((a: number, d: any) => a + d.size, 0)
        let got = 0
        const prog = (n: number, cached: boolean) => { got += n; onProgress?.({key, loaded: got, total, cached}) }
        const graph = await fetchBytes(rel(m.graph), null, cache)
        const externalData = []
        for (const d of m.externalData) externalData.push({path: d.path, data: await fetchBytes(rel(d.url), prog, cache)})
        this.sessions[key] = await this.ort.InferenceSession.create(graph, {executionProviders: [this.provider], graphOptimizationLevel: this.optimization, externalData})
        return this.sessions[key]
    }

    /**
     * Loads the shared VAE and the task's UNet. Each UNet holds about 1.7 GB of GPU memory: the other tasks' UNets are
     * released first unless `keepOthers`.
     */
    async load(task: MarigoldTask, onProgress?: (p: MarigoldProgress) => void, {keepOthers = false, decoder = 'full' as 'full' | 'tiny'} = {}) {
        const t = MARIGOLD_TASKS[task]
        if (!t) throw new Error('unknown task ' + task)
        if (!keepOthers) for (const k of Object.keys(MARIGOLD_TASKS) as MarigoldTask[]) if (k !== task) await this.unload(k)
        await this._session('vae_encoder', onProgress)
        await this._session(decoder === 'tiny' ? 'taesd_decoder' : 'vae_decoder', onProgress)
        await this._session(t.unet, onProgress)
    }
    async unload(task: MarigoldTask) {
        const key = MARIGOLD_TASKS[task]?.unet
        if (key && this.sessions[key]) { await this.sessions[key].release(); delete this.sessions[key] }
    }
    /** Releases all models (their GPU memory). */
    async dispose() {
        for (const s of Object.values(this.sessions)) await s.release()
        this.sessions = {}
    }

    /** Runs one task on an RGBA image (rows top to bottom). Call {@link load} for the task (and decoder) first. */
    async predict(rgba: ArrayLike<number>, W: number, H: number, {task = 'normals', steps = 4, resolution = 768, seed = 2024, noise = null,
        matchInputResolution = true, decoder = 'full', onStep}: MarigoldPredictOptions = {}): Promise<MarigoldResult> {
        const {ort} = this, t = MARIGOLD_TASKS[task], T = t.targets.length, tm: Record<string, number> = {}
        const enc = this.sessions.vae_encoder, dec = this.sessions[decoder === 'tiny' ? 'taesd_decoder' : 'vae_decoder'], unet = this.sessions[t.unet]
        if (!enc || !dec || !unet) throw new Error(`call load('${task}', undefined, {decoder: '${decoder}'}) first`)
        let t0 = performance.now()
        const pre = preprocess(rgba, W, H, resolution)
        const h = pre.PH / 8, w = pre.PW / 8, L = 4 * h * w
        tm.pre = performance.now() - t0; t0 = performance.now()
        const lat = (await enc.run({image: new ort.Tensor('float32', pre.data, [1, 3, pre.PH, pre.PW])})).latent.data as Float32Array
        tm.encode = performance.now() - t0; t0 = performance.now()
        if (noise && noise.length !== T * L) throw new Error(`noise has ${noise.length} values, expected ${T * L}`)
        let x = noise ?? gaussian(T * L, seed)
        const sample = new Float32Array((1 + T) * L), ts = ddimTimesteps(steps)
        for (let i = 0; i < ts.length; i++) {
            sample.set(lat, 0); sample.set(x, L)
            const out = await unet.run({sample: new ort.Tensor('float32', sample, [1, 4 * (1 + T), h, w]), timestep: new ort.Tensor('int64', BigInt64Array.from([BigInt(ts[i])]), [1])})
            x = ddimStep(this._ac, out.out.data, ts[i], x, steps)
            onStep?.(i + 1, ts.length)
        }
        tm.unet = performance.now() - t0; t0 = performance.now()
        const OH = matchInputResolution ? H : pre.nh, OW = matchInputResolution ? W : pre.nw
        const maps: Record<string, Float32Array> = {}, n = pre.nh * pre.nw, P = pre.PH * pre.PW, N = OH * OW
        for (let k = 0; k < T; k++) {
            const img = (await dec.run({latent: new ort.Tensor('float32', x.slice(k * L, (k + 1) * L), [1, 4, h, w])})).image.data as Float32Array // 3 x PH x PW, raw
            const tg = t.targets[k], C = tg.space === 'depth' ? 1 : 3
            let crop = new Float32Array(C * n)
            for (let y = 0; y < pre.nh; y++) for (let xx = 0; xx < pre.nw; xx++) {
                const s = y * pre.PW + xx, o = y * pre.nw + xx
                if (C === 1) crop[o] = (clip1((img[s] + img[P + s] + img[2 * P + s]) / 3) + 1) / 2
                else for (let c = 0; c < 3; c++) crop[c * n + o] = tg.space === 'normals' ? clip1(img[c * P + s]) : (clip1(img[c * P + s]) + 1) / 2
            }
            if (tg.space === 'normals') normalizeNormals(crop, n)
            if (OH !== pre.nh || OW !== pre.nw) {
                crop = resample(crop, C, pre.nh, pre.nw, OH, OW, false)
                if (tg.space === 'normals') normalizeNormals(crop, N)
            }
            if (C === 1) { maps[tg.name] = crop; continue }
            if (tg.sub) { tg.sub.forEach((s, ci) => { if (s) maps[s] = crop.slice(ci * N, (ci + 1) * N) }); continue }
            const hwc = new Float32Array(3 * N)
            for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) hwc[3 * i + c] = crop[c * N + i]
            maps[tg.name] = hwc
        }
        tm.decode = performance.now() - t0
        return {width: OW, height: OH, maps, timings: tm}
    }
}

// ---------- lighting estimation from the 'lighting' and 'normals' maps ----------
// A diffuse surface with albedo A under irradiance E has the radiance A * E / π (three.js: BRDF_Lambert). Marigold's
// lighting task gives photo ≈ albedo * shading + residual, with shading up to a scale k, so k * shading ≈ E / π.

/** sRGB-encoded value in [0, 1] to linear (the sRGB EOTF). */
export const srgbToLinear = (c: number) => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
/** linear value to sRGB-encoded. */
export const linearToSrgb = (c: number) => c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055

/**
 * The scale k for which photo ≈ albedo * k * shading (Marigold's shading is up to a scale, its albedo is not): the median
 * of luminance(photo) / luminance(albedo * shading) over the pixels where albedo * shading is not dark, so the residual
 * (highlights) does not pull it up.
 * @param photo - RGBA bytes, sRGB (rows top to bottom), the same size as the maps
 * @param albedo - linear H*W*3, from the 'lighting' task
 * @param shading - linear H*W*3, from the 'lighting' task
 */
export function shadingScale(photo: ArrayLike<number>, albedo: Float32Array, shading: Float32Array, step = 3) {
    const lum = (r: number, g: number, b: number) => 0.2126 * r + 0.7152 * g + 0.0722 * b
    const ratios: number[] = []
    for (let i = 0, n = albedo.length / 3; i < n; i += step) {
        const as = lum(albedo[3 * i] * shading[3 * i], albedo[3 * i + 1] * shading[3 * i + 1], albedo[3 * i + 2] * shading[3 * i + 2])
        if (as < 0.01) continue
        ratios.push(lum(srgbToLinear(photo[4 * i] / 255), srgbToLinear(photo[4 * i + 1] / 255), srgbToLinear(photo[4 * i + 2] / 255)) / as)
    }
    if (!ratios.length) return 1
    ratios.sort((a, b) => a - b)
    return ratios[ratios.length >> 1]
}

/**
 * The irradiance basis of three.js `shGetIrradianceAt` / `SphericalHarmonics3.getIrradianceAt` (the cosine-convolved
 * real SH, coefficient order y, z, x, xy, yz, 3z²-1, xz, x²-y²): irradiance(n) = Σ coefficient[i] * basis[i](n).
 */
export function shIrradianceBasis(x: number, y: number, z: number, out = new Float64Array(9)) {
    out[0] = 0.886227
    out[1] = 2 * 0.511664 * y; out[2] = 2 * 0.511664 * z; out[3] = 2 * 0.511664 * x
    out[4] = 2 * 0.429043 * x * y; out[5] = 2 * 0.429043 * y * z; out[6] = 0.743125 * z * z - 0.247708
    out[7] = 2 * 0.429043 * x * z; out[8] = 0.429043 * (x * x - y * y)
    return out
}

export interface LightingEstimate {
    /** 9 RGB coefficients for a three.js `LightProbe` (`sh.coefficients[i].set(...sh[i])`), in the camera frame of the normals */
    sh: [number, number, number][]
    /** the main light of an ambient + directional fit: direction towards the light (unit, camera frame) */
    direction: [number, number, number]
    /** its irradiance (three.js `DirectionalLight` color * intensity) */
    directional: [number, number, number]
    /** the constant irradiance around it (three.js `AmbientLight` color * intensity) */
    ambient: [number, number, number]
    /** relative RMS error of the SH fit and of the ambient + directional fit (0 is exact) */
    error: {sh: number, directional: number}
}

/**
 * Fits the lighting of a photo from its normals and diffuse shading: a 9-coefficient SH irradiance (three.js `LightProbe`)
 * by least squares, and from its first band the main light direction, with an ambient + directional fit along it.
 * Only the directions the visible surfaces face are constrained; a small ridge keeps the rest near zero.
 * @param normals - H*W*3 camera-space unit normals (the 'normals' task)
 * @param shading - H*W*3 linear shading times its scale (`shadingScale`), so that irradiance = π * shading
 * @param options.step - use every step-th pixel (default 2); options.mask - per pixel weight (0 skips)
 */
export function fitLighting(normals: Float32Array, shading: Float32Array, {step = 2, mask = undefined as ArrayLike<number> | undefined, ridge = 1e-3} = {}): LightingEstimate {
    const n = normals.length / 3, B = new Float64Array(9)
    const M = new Float64Array(81), rhs = [new Float64Array(9), new Float64Array(9), new Float64Array(9)]
    let count = 0, sumSq = 0
    for (let i = 0; i < n; i += step) {
        const w = mask ? mask[i] : 1
        if (!w) continue
        shIrradianceBasis(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2], B)
        for (let a = 0; a < 9; a++) {
            for (let b = a; b < 9; b++) M[a * 9 + b] += w * B[a] * B[b]
            for (let c = 0; c < 3; c++) rhs[c][a] += w * B[a] * Math.PI * shading[3 * i + c]
        }
        for (let c = 0; c < 3; c++) sumSq += w * (Math.PI * shading[3 * i + c]) ** 2
        count += w
    }
    for (let a = 0; a < 9; a++) for (let b = 0; b < a; b++) M[a * 9 + b] = M[b * 9 + a]
    let tr = 0
    for (let a = 0; a < 9; a++) tr += M[a * 9 + a]
    for (let a = 0; a < 9; a++) M[a * 9 + a] += ridge * tr / 9
    const coef = rhs.map(r => solveSPD(M, r, 9))
    const sh = Array.from({length: 9}, (_, i) => [coef[0][i], coef[1][i], coef[2][i]] as [number, number, number])

    // main light: the first band points to it (Sloan, "Stupid Spherical Harmonics Tricks"; luminance weights). With
    // normals on one hemisphere that is only a start: the ambient + directional model, π * shading ≈ a + c * max(0, n·d),
    // is then fitted over d by a local search on the sphere (a and c by least squares for each d).
    const L = (i: number) => 0.2126 * coef[0][i] + 0.7152 * coef[1][i] + 0.0722 * coef[2][i]
    const norm = (v: number[]) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l] as [number, number, number] }
    let d = norm([L(3), L(1), L(2)])
    const idx: number[] = []
    for (let i = 0; i < n; i += step) if (!mask || mask[i]) idx.push(i)
    const sub = idx.length > 40000 ? idx.filter((_, j) => j % Math.ceil(idx.length / 40000) === 0) : idx
    const ambDir = (dd: number[], pts: number[]) => {
        let s11 = 0, s12 = 0, s22 = 0, yy = 0
        const t1 = [0, 0, 0], t2 = [0, 0, 0]
        for (const i of pts) {
            const w = mask ? mask[i] : 1
            const f = Math.max(0, normals[3 * i] * dd[0] + normals[3 * i + 1] * dd[1] + normals[3 * i + 2] * dd[2])
            s11 += w; s12 += w * f; s22 += w * f * f
            for (let c = 0; c < 3; c++) { const y = Math.PI * shading[3 * i + c]; t1[c] += w * y; t2[c] += w * f * y; yy += w * y * y }
        }
        const det = s11 * s22 - s12 * s12
        const a = [0, 0, 0], k = [0, 0, 0]
        let err = 0
        for (let c = 0; c < 3; c++) {
            k[c] = det > 1e-12 ? Math.max(0, (s11 * t2[c] - s12 * t1[c]) / det) : 0
            a[c] = (t1[c] - k[c] * s12) / (s11 || 1)
            // squared error of a + k f against y, from the sums
            err += a[c] * a[c] * s11 + k[c] * k[c] * s22 + 2 * a[c] * k[c] * s12 - 2 * a[c] * t1[c] - 2 * k[c] * t2[c]
        }
        return {a, k, err: err + yy}
    }
    let best = ambDir(d, sub)
    for (let ang = 0.3; ang > 0.002; ang /= 2) {
        let moved = true
        while (moved) {
            moved = false
            // two tangent directions at d
            const up = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]
            const t1v = norm([up[1] * d[2] - up[2] * d[1], up[2] * d[0] - up[0] * d[2], up[0] * d[1] - up[1] * d[0]])
            const t2v = [d[1] * t1v[2] - d[2] * t1v[1], d[2] * t1v[0] - d[0] * t1v[2], d[0] * t1v[1] - d[1] * t1v[0]]
            for (const [u, v] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
                const cand = norm([0, 1, 2].map(c => d[c] + Math.tan(ang) * (u * t1v[c] + v * t2v[c])))
                const r = ambDir(cand, sub)
                if (r.err < best.err - 1e-12) { best = r; d = cand; moved = true }
            }
        }
    }
    const fin = ambDir(d, idx)
    const ambient = fin.a as [number, number, number], directional = fin.k as [number, number, number]
    let errSh = 0
    for (const i of idx) {
        const w = mask ? mask[i] : 1
        shIrradianceBasis(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2], B)
        for (let c = 0; c < 3; c++) {
            let e = 0
            for (let k = 0; k < 9; k++) e += coef[c][k] * B[k]
            errSh += w * (e - Math.PI * shading[3 * i + c]) ** 2
        }
    }
    const errDir = Math.max(0, fin.err)
    const rel = (e: number) => sumSq ? Math.sqrt(e / sumSq) : 0
    return {sh, direction: d, directional, ambient, error: {sh: rel(errSh), directional: rel(errDir)}}
}

// Cholesky solve of a symmetric positive definite system (row-major n x n)
function solveSPD(A: Float64Array, b: Float64Array, n: number) {
    const Lm = new Float64Array(n * n)
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
        let s = A[i * n + j]
        for (let k = 0; k < j; k++) s -= Lm[i * n + k] * Lm[j * n + k]
        Lm[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / Lm[j * n + j]
    }
    const y = new Float64Array(n), x = new Float64Array(n)
    for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= Lm[i * n + k] * y[k]; y[i] = s / Lm[i * n + i] }
    for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= Lm[k * n + i] * x[k]; x[i] = s / Lm[i * n + i] }
    return x
}
