// Local dev server with the layout the pages have on threepipe cloud (npm run dev, then http://localhost:8790/demo/):
//   /marigold-webgpu.js   -> dist/ (the local build)
//   /ort/*                -> node_modules/onnxruntime-web/dist/* (the test and bench pages)
//   /test/data/*          -> redirect to the reference data on threepipe cloud
//   everything else       -> pages/
// localhost is a secure context, so WebGPU and the Cache API work.
import http from 'node:http'
import fs from 'node:fs'
import path from 'node:path'

const root = path.resolve(import.meta.dirname, '..'), port = +(process.env.PORT || 8790)
const CDN = 'https://files.threepipe.org/p/marigold-webgpu'
const TYPES = {'.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.ts': 'text/plain', '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css', '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml'}

function resolve(url) {
    if (url.startsWith('/marigold-webgpu.')) return path.join(root, 'dist', url.slice(1))
    if (url.startsWith('/ort/')) return path.join(root, 'node_modules/onnxruntime-web/dist', url.slice(5))
    return path.join(root, 'pages', url.endsWith('/') ? url + 'index.html' : url)
}
http.createServer((req, res) => {
    const url = decodeURIComponent(new URL(req.url, 'http://x').pathname)
    if (url === '/') { res.writeHead(302, {location: '/demo/'}); return res.end() }
    if (url.startsWith('/test/data/')) { res.writeHead(302, {location: CDN + url}); return res.end() }
    const file = resolve(url)
    if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end('not found') }
    res.writeHead(200, {'content-type': TYPES[path.extname(file)] || 'application/octet-stream', 'cache-control': 'no-cache'})
    fs.createReadStream(file).pipe(res)
}).listen(port, () => console.log(`http://localhost:${port}/demo/  (test: /test/, bench: /bench/)`))
