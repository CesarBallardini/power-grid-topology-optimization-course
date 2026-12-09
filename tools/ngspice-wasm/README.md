# ngspice compiled to WebAssembly

This folder compiles [ngspice](https://ngspice.sourceforge.io/) as a shared library (`--with-ngshared`) to
WebAssembly with Emscripten, inside Docker. The result is two files that the site's SPICE widget uses:

- `docs/assets/js/ngspice/ngspice.js`: an ES6 module that exports the `createNgspice` factory.
- `docs/assets/js/ngspice/ngspice.wasm`: the simulator.

`docs/assets/js/ngspice/LICENSE-ngspice.txt` carries ngspice's licence (Modified BSD), which ships with the
binary.

## Pinned versions

| Component | Version | How it is pinned |
| --- | --- | --- |
| Emscripten | `emscripten/emsdk:7.0.3` (emcc 7.0.3) | tag and digest `sha256:703408bd…6a11` in the `Dockerfile` |
| ngspice | 47 (latest stable on SourceForge) | `NGSPICE_VERSION` and `NGSPICE_SHA256` in the `Dockerfile`; the download is checked with `sha256sum -c` |

To upgrade, change those values together, build again and run the smoke test; if a patch in `patches/` no longer
applies, the build fails and the patch has to be redone against the new version.

## Requirements

- Docker with BuildKit (Docker Desktop, or Docker Engine 23 or later).
- Bash. On Windows, Git Bash works: `build.sh` exports `MSYS_NO_PATHCONV=1` and converts paths with `cygpath`.
- About 5 GB free for the emsdk image (3.3 GB) and the build cache. After the build you can free them with
  `docker builder prune -f` and `docker rmi emscripten/emsdk:7.0.3`.
- Node 18 or later, only for the smoke test (or a `node` container).

## Build

From the repository root:

```bash
tools/ngspice-wasm/build.sh
```

The script runs `docker build --target artifacts --output type=local,...` on this folder and copies `ngspice.js`
and `ngspice.wasm` to `docs/assets/js/ngspice/`. No containers are left behind: the final stage of the
`Dockerfile` is `FROM scratch` and holds only the two files. Optional variables:

- `OUT_DIR=<folder>`: another destination folder.
- `DOCKER_ARGS=--no-cache`: build from scratch.

The first build takes a few minutes (downloading the image and ngspice, `configure` and `make`); later builds
reuse Docker's cache.

## What the Dockerfile does

1. Downloads `ngspice-47.tar.gz` and checks its sha256.
2. Applies every `patches/*.patch`, in alphabetical order, with `patch -p1`. If one does not apply, the build
   stops. `*.patch.example` files are ignored.
3. `emconfigure ./configure --host=wasm32-unknown-emscripten --with-ngshared --disable-debug --without-x
   --disable-openmp --disable-xspice --disable-osdi --with-readline=no --with-fftw3=no --prefix=/ngspice`.
4. `emmake make STATIC= libngspice_la_CFLAGS= libngspice_la_LDFLAGS=`. With `--with-ngshared`, ngspice passes
   `-shared` to libtool for each object, and libtool, which does not support shared libraries under Emscripten,
   fails with "cannot build a shared library". Emptying those variables produces a single static
   `src/.libs/libngspice.a`.
5. Links with `em++` (the HICUM L2 model is C++) an ES6 module (`-sMODULARIZE=1 -sEXPORT_ES6=1
   -sEXPORT_NAME=createNgspice -sENVIRONMENT=web,worker,node`) with growable memory and table, the functions
   `ngSpice_Init`, `ngSpice_Command`, `ngSpice_Circ`, `ngGet_Vec_Info`, `ngSpice_AllVecs`, `ngSpice_CurPlot`,
   `ngSpice_AllPlots`, `malloc` and `free`, and the methods `addFunction`, `removeFunction`, `stringToUTF8`,
   `UTF8ToString`, `lengthBytesUTF8`, `HEAP*` and `FS`.

Key decisions:

- **No pthreads.** Shared ngspice uses a thread for `bg_run`; here there are no threads and the worker uses the
  synchronous `run` command. The main thread enforces the 5 s limit by terminating the worker.
- **No XSPICE and no OSDI.** Their models (`.cm`, `.osdi`) are loaded with `dlopen()`, which does not exist in
  this module.
- **Minimal spinit.** The `spinit` file in this folder is embedded in the in-memory file system, at
  `/ngspice/share/ngspice/scripts/spinit`, where ngspice looks for it. It defines the usual aliases and
  `set no_mem_check`: without `/proc/meminfo`, ngspice would believe there is no memory and warn on every `.tran`.
- **setjmp/longjmp.** ngspice returns from fatal errors with `longjmp`; Emscripten's default mode is enough
  because compilation and linking both use it.

## Patches

There are two kinds of file in `patches/`:

- `00-no-xspice-rshunt.patch` is always applied: ngspice-47 does not compile without XSPICE because
  `cktsopt.c` uses `OPT_ENH_RSHUNT`, which is declared only with XSPICE. The patch declares it without XSPICE
  too.
- `01-safe-exit.patch.example` is an example that is **not** applied: it intercepts fatal errors in
  `shared_exit()` (without the `usleep()` busy wait and with a message of its own). To enable it, rename it to
  `01-safe-exit.patch` and run `build.sh` again. Its header explains how to write your own patch.

To create a patch: extract the tarball into two folders `a/` and `b/`, edit `b/` and produce
`diff -u a/src/file.c b/src/file.c > patches/NN-description.patch`. The text before the first `---` line is
ignored, so it can carry an explanation.

## Sizes

Build with emsdk 7.0.3 and ngspice 47:

| File | Size | With gzip -9 | With brotli -q 11 |
| --- | --- | --- | --- |
| `ngspice.wasm` | 4 878 190 B (4.7 MiB) | 1 630 051 B (1.6 MiB) | 1 085 646 B (1.0 MiB) |
| `ngspice.js` | 76 512 B (75 KiB) | 20 957 B (20 KiB) | — |

GitHub Pages serves `.wasm` files gzip-compressed. The browser downloads the engine only when the user presses
**Simulate** for the first time.

## Smoke test

`test/node-smoke.mjs` loads `ngspice.js` and `spice-core.js` (the same logic the browser worker uses) and checks
numerical results: a voltage divider in `.op` (V(2) = 5 V with an error below 1e-9), the charging of an RC in
`.tran` against \(1 - e^{-t/\tau}\), the transfer function of a low-pass filter in `.ac`, a `.dc` sweep, syntax
errors and the engine's recovery after a `quit`.

From the repository root:

```bash
node tools/ngspice-wasm/test/node-smoke.mjs
```

Without Node installed, with this repository's Node wheel:

```bash
uv run --no-project --with nodejs-wheel-binaries python -m nodejs_wheel tools/ngspice-wasm/test/node-smoke.mjs
```

Or with Docker (in Git Bash, prefix `MSYS_NO_PATHCONV=1` and use a `C:/...` path):

```bash
docker run --rm -v "$PWD:/work:ro" -w /work node:24.22.2-bookworm-slim node tools/ngspice-wasm/test/node-smoke.mjs
```

## Use from JavaScript

```js
import createNgspice from './ngspice.js';
import { NgspiceSession } from './spice-core.js';

const session = await NgspiceSession.create(createNgspice);
const r = session.run('divider\nV1 1 0 10\nR1 1 2 1k\nR2 2 0 1k\n.op\n.end');
// r = { ok, plot: 'op1', analysis: 'op', vectors: [{ name, type, unit, length, real | complex }],
//       logs, errors, warnings, elapsedMs }
```

In the browser it is used through `spice-client.js` (shared worker, 5 s limit) and `spice-embed.js`.
