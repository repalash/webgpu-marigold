# Contributing

Issues and pull requests are welcome: bugs, browsers or GPUs where it fails, speedups, new Marigold tasks or checkpoints.

## Setup

```bash
npm install
npm run dev      # builds, then serves the pages on http://localhost:8790 (demo, test, bench)
npm test         # builds, then runs the unit tests (Node)
```

- `src/marigold-webgpu.ts` is the whole runtime. It only depends on onnxruntime-web, which the caller passes in (`ort`),
  so it works with any build of it (the npm package, a CDN, a bundler).
- The unit tests (`test/`) compare the CPU parts (DDIM scheduler, noise, resampling, preprocessing) with diffusers and
  PyTorch values from `scripts/gen_unit_refs.py`.
- The models are tested in a browser with WebGPU: `/test/` runs a task on the reference photo with the same noise as an
  fp32 diffusers run and reports the PSNR (normals about 47 dB, depth 44 dB, albedo 42 dB at 768 px). A change to
  preprocessing, scheduling or post-processing should keep these.
- `/bench/` times each model alone.

## Models

The ONNX models are built by the Python scripts in `scripts/` (see [scripts/README.md](scripts/README.md)) and hosted on
threepipe cloud. A new model set gets a new index (`models/<name>.json` style, see [models/README.md](models/README.md));
`MarigoldWeb({models})` loads any index, so a self-hosted copy works the same way.

## Pull requests

- Keep the module free of dependencies, and its API typed (the `.d.ts` is generated from the source).
- Say what you tested: the unit tests, and for runtime changes the `/test/` PSNR and the browser and GPU.
- Add a line to [CHANGELOG.md](CHANGELOG.md).

## Releasing

1. Bump `version` in `package.json` (semver) and move the changelog lines under the new version.
2. Merge to `main`. The `Publish to npm` workflow publishes the version if it is not on npm yet (after approval of the
   `npm-publish` environment, with npm trusted publishing and provenance) and tags it `v<version>`.
3. `npm run upload` puts the build on threepipe cloud under `p/marigold-webgpu/v<version>/` (needs a threepipe cloud key).

Setting up publishing, once:

1. Publish the first version by hand (`npm login`, then `npm publish`): npm needs the package to exist before a trusted
   publisher can be added to it.
2. On npmjs.com, package settings, Trusted publishing: GitHub Actions, this repository, workflow `publish.yml`,
   environment `npm-publish`.
3. In the GitHub repository settings: give the `npm-publish` environment required reviewers, and add the repository
   variable `NPM_PUBLISH` = `true`. Until then the workflow skips publishing.
