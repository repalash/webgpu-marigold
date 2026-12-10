# Uploads the built module and the test pages to threepipe cloud (run `npm run upload`):
#   p/marigold-webgpu/<version>/marigold-webgpu.js + .d.ts   pinned, for apps (e.g. the threepipe marigold-relight example)
#   p/marigold-webgpu/marigold-webgpu.js                      latest, used by the test and bench pages
#   p/marigold-webgpu/test/index.html, bench/index.html
# The pages also need p/marigold-webgpu/ort/ (onnxruntime-web dist) and test/data/ (reference tensors), uploaded once.
import json, os, subprocess, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
v = json.load(open(os.path.join(root, 'package.json')))['version']
pairs = []
for f in ['marigold-webgpu.js', 'marigold-webgpu.d.ts']:
    pairs.append(f'{root}/dist/{f}::v{v}/{f}')
pairs.append(f'{root}/dist/marigold-webgpu.js::marigold-webgpu.js')
for p in ['test', 'bench', 'demo']:
    pairs.append(f'{root}/pages/{p}/index.html::{p}/index.html')
sys.exit(subprocess.call([sys.executable, os.path.join(root, 'scripts/upload.py'), 'p/marigold-webgpu', *pairs], env={**os.environ, 'FORCE': '1'}))
