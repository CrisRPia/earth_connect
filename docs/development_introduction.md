# Earth Connect — Development Introduction

Welcome to **Earth Connect**. This guide explains how the codebase is structured, how the data and GPU pipelines fit together, how to run and verify changes locally, and where to plug in new product features (UI panels, presets, AI assistant/chat workflows, or new planetary comparisons) without having to touch the 3D engine internals.

---

## 1. What Earth Connect Does & The Core Mental Model

Earth Connect helps users explore planetary analogues: pick a site on the **Moon** or **Mars** (or define custom geophysical criteria), write or generate a scoring function in **WGSL** (`fn score(cell: EarthCell) -> f32`), and evaluate it across **~31.88 million valid 4 km Earth cells** (out of 35.55 million stored MODIS sinusoidal addresses) in roughly **14 ms** on the user's GPU, painted live onto an interactive 3D Earth/Moon/Mars sky.

The app serves two routes from a single bundle:

- **`/` — Landing Page & Editorial (`src/hero/`):** Opens with a WebGPU Mars-to-Earth bridge and stardust constellation title, transitions through a gravitational black-hole lens into an editorial showcase (live rotatable Equal Earth analogue map, assistant trace preview, and crew stage), and closes on a mirrored Moon-to-Earth vista. The heavy Monaco/WGSL workbench is **not** loaded here; it is lazily imported only when entering `/find` (or prefetched on CTA hover).
- **`/find` — Shared Sky Workspace (`src/workspace/`):** The full interactive 3D Earth/Moon/Mars explorer paired with a dockable Monaco/VS Code WGSL editor, live language server, and point-sampling tools.

### The Crucial Architectural Shift ("Where is the database?")

If you are coming from a traditional web app (React frontend → REST/GraphQL API → SQL/DuckDB database → server cache), Earth Connect works differently:

- **There is no database or backend query engine for Earth scoring.**
- Core runtime assets — **36 Zstandard-compressed Earth data chunks**, base terrain heightfields (`ECT2`), starfield, and planetary albedo maps (**43 active files, ~172.5 MB** in [`cdn/pinned-release.json`](../cdn/pinned-release.json)) — are hosted on a static Cloudflare CDN (`https://earth-connect-assets.pages.dev`).
- On first visit, the browser downloads the active release, verifies every file's SHA-256 hash, and caches it in **IndexedDB** (`earth-connect-release-data`). Subsequent loads read directly from IndexedDB with zero network transfer.
- A pool of **3–6 Web Workers** (scaled to `navigator.hardwareConcurrency`) decompresses the `.zst` chunks via a Rust-compiled `zstd.wasm` module into compact **EPB2** payloads and uploads them to WebGPU, where a compute shader losslessly unpacks **EPB2 → EPB1** straight into **~534 MB of GPU storage buffers** with zero CPU readback.
- Every query compiles the user's WGSL `score(cell)` function into a **WebGPU compute shader** and executes it locally on the user's GPU. Because queries run locally in ~14 ms, **no server-side query cache is needed for Earth scoring**.
- High-resolution zoom imagery and terrain tiles (**ECV3** Hilbert-ordered AV1/AVIF packs) are **streamed on demand** over HTTP range requests from R2 as you zoom in, rather than downloaded upfront.

### What the External Backend (`Earth Index API`) Is Used For

The external service ([`src/earthIndexApi.ts`](../src/earthIndexApi.ts), defaulting to `https://earth-index-crisrpia.fly.dev`, overridable via `VITE_EARTH_INDEX_API_URL`) uses ConnectRPC / gRPC-Web and is only called for **live Moon and Mars point sampling**:

- When a user clicks a spot on the Moon or Mars — or writes `moon_point(lat, lon)` / `mars_point(lat, lon)` in a WGSL shader — the client calls `samplePoint(body, latitude, longitude)` to retrieve terrain, temperature, composition, illumination, and radar measurements for that exact coordinate.
- Results are cached in memory by [`src/workspace/planetaryPointCache.ts`](../src/workspace/planetaryPointCache.ts).
- Everything else — Earth scoring, contrast calibration, 3D rendering, on-demand tile decoding, and WGSL language analysis — runs **100% locally in the browser**.

---

## 2. High-Level Architecture

```mermaid
flowchart LR
  subgraph CDN["Static Assets (Cloudflare Pages & R2)"]
    Release["Pinned Core Release\n36 .zst EPB2 Chunks + Base Terrain/Maps\n(~172.5 MB active)"]
    ECV3["On-Demand ECV3 Packs\nHilbert AV1/AVIF Zoom Tiles\n(HTTP Range Requests)"]
  end

  subgraph Backend["External API (ConnectRPC)"]
    API["Earth Index API\nsamplePoint(moon | mars, lat, lon)"]
  end

  subgraph Browser["Browser (COOP/COEP Isolated + WebGPU)"]
    IDB["IndexedDB Cache\n(workspaceRelease.ts)"]
    Workers["3–6× Zstd WASM Workers\n(decoder-pool.ts)"]
    Hero["Landing Hero & Editorial\nRoute / (src/hero/)"]
    IDE["Monaco / VS Code Workbench\n+ wgsl-analyzer-web WASM LSP\nLazy Route /find"]
    WS["Workspace State & BootGraph\n(SharedSkyWorkspace.tsx, useEarthWorkspace.ts)"]
    Score["EarthScore GPU Compute\nEPB2→EPB1 Unpack + 35.55M Cell Scoring\n(src/earth-score/)"]
    Render["SurfaceRenderer + SolarScene\nCDLOD Terrain + ECV3 Tiles + GPU BC7 + PostProcess\n(src/shader-test/ + src/workspace/)"]
    Canvas["WebGPU Canvas\n(Earth, Moon, Mars, Sky, Loupe)"]

    Release --> IDB
    IDB --> Workers --> Score
    IDB --> Render
    ECV3 -->|"zoom-triggered range reads"| Render
    Hero -->|"live Atlas + hero bridges"| Render
    Hero -->|"live Atlas queries"| Score
    IDE <--> WS
    WS <-->|"moon_point / mars_point"| API
    WS -->|"WGSL + sampled points"| Score
    Score -->|"chunked GPU buffers"| Render
    WS -->|"camera, focus, projection, markers"| Render
    Render --> Canvas
  end
```

The codebase is organized into **five clean subsystems**:

| Subsystem                    | Location                                                                                                            | Responsibility                                                                                                                                                                                                                                      |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Landing Hero & Editorial** | [`src/hero/`](../src/hero/)                                                                                         | `/` experience: WebGPU Mars→Earth & Moon→Earth vistas, black-hole scroll lens, worker-rasterized stardust constellation title & logo, live rotatable Equal Earth Atlas with peak-tracking optical loupe, Copilot trace preview, and Crew stage.     |
| **Workspace UI & IDE**       | [`src/workspace/`](../src/workspace/)                                                                               | Startup progress screen (`BootGraph` DAG), `/find` React workspace shell, lazy-loaded Monaco/VS Code tabs, WGSL language server, Moon/Mars point picking & caching, and solar-system scene orchestration.                                           |
| **Earth Score Compute**      | [`src/earth-score/`](../src/earth-score/)                                                                           | Standalone WebGPU compute library: Zstd worker decoding, GPU `EPB2 → EPB1` lossless unpacking, WGSL shader compilation/lowering, and full-world scoring dispatch.                                                                                   |
| **WebGPU 3D Renderer**       | [`src/shader-test/`](../src/shader-test/) + [`src/workspace/shaders/`](../src/workspace/shaders/)                   | Custom WebGPU engine: CDLOD quadtree Earth/Moon/Mars terrain, rotatable Equal Earth map, HTTP-streamed `ECV3` virtual tiles, GPU BC7 Mode 6 compression, score texture packing & GPU histogram, motion blur, atmospheres, bloom, and optical loupe. |
| **Tooling & Pipelines**      | [`scripts/`](../scripts/), [`cdn/`](../cdn/), [`tools/`](../tools/), [`vendor/`](../vendor/), [`tests/`](../tests/) | Offline dataset, terrain (`ECT2`), and `ECV3` tile build scripts, CDN release pinning, Rust WASM Zstd decoder, generated ConnectRPC protobuf stubs, and automated unit/GPU tests.                                                                   |

---

## 3. Getting Started & Daily Workflow

### Prerequisites

- **Node.js 24+** and **npm**
- A **WebGPU-capable browser** (Chrome / Chromium / Edge on desktop, or Firefox with WebGPU enabled)
- **[`prek`](https://github.com/j178/prek)** (recommended) for running pre-commit hooks locally
- **Python 3 + `ruff`** (only needed if you edit offline asset scripts in `scripts/`)

### First-Time Setup

```bash
npm install
prek install   # installs .git/hooks/pre-commit (Biome + Ruff + syntax checks)
npm run dev    # starts Vite at http://localhost:5173/
```

On the first visit to `http://localhost:5173/`, the startup screen downloads the pinned core asset bundle into IndexedDB and boots the landing page at `/` (go directly to `http://localhost:5173/find` to skip straight to the workspace). To force a fresh CDN download later, append `?refreshCache=1`.

### Common Commands

| Command                    | What it does                                                                                                                     |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `npm run dev`              | Starts Vite dev server with required `COOP`/`COEP` headers.                                                                      |
| `npm run format`           | Formats TS/TSX/JS/MJS/CSS/JSON/HTML/MD with Biome (`biome.json`).                                                                |
| `npm run format:check`     | Checks formatting without modifying files.                                                                                       |
| `npm run lint`             | Runs ESLint across the repo.                                                                                                     |
| `npx tsc -b --noEmit`      | Full TypeScript project-reference typecheck.                                                                                     |
| `npm run test:shader`      | Fetches render assets if needed and runs all **81** Node `--test` unit tests.                                                    |
| `npm run test:compute`     | Fetches compute data and runs `tests/earth-score/compute.test.ts`.                                                               |
| `npm run test:compute:gpu` | Builds `earth-score` bundle and runs WebGPU compute tests via Playwright.                                                        |
| `npm run build`            | Production build into `dist/` (includes `public/`).                                                                              |
| `npm run build:pages`      | Cloudflare Pages build into `dist-pages/` (copies `public/_headers`, omits large local `public/` assets so the CDN serves them). |
| `npm run fetch:assets`     | Downloads pinned CDN assets into `public/` for local offline dev/tests.                                                          |

### Why `COOP` / `COEP` Headers Matter

[`vite.config.ts`](../vite.config.ts) (and [`public/_headers`](../public/_headers) in production) sends:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: credentialless
```

This enables `SharedArrayBuffer`, which the embedded `wgsl-analyzer-web` WASM language server needs. Any new external URLs or APIs you fetch from the browser must support CORS without requiring cookies under `COEP: credentialless`.

---

## 4. Guided Codebase Tour (Recommended Reading Order)

If you want to understand the repo from top to bottom, read it in this order:

### A. App Boot, Asset Caching & Startup Phases

1. [`index.html`](../index.html) → [`src/workspace/pagesBootstrap.ts`](../src/workspace/pagesBootstrap.ts) → [`src/workspace/pagesApp.tsx`](../src/workspace/pagesApp.tsx) — HTML shell, pre-React bootstrap, and route shell (`/` hero vs. lazy-loaded `/find` workspace).
2. [`src/workspace/WorkspaceStartup.tsx`](../src/workspace/WorkspaceStartup.tsx) — Startup screen with the worker-rendered constellation logo ([`src/hero/ConstellationLogo.tsx`](../src/hero/ConstellationLogo.tsx)); downloads/verifies core CDN assets via [`workspaceRelease.ts`](../src/workspace/workspaceRelease.ts), resolves URLs via [`workspaceAssets.ts`](../src/workspace/workspaceAssets.ts), and prewarms the WebGPU device/world via [`workspacePrewarm.ts`](../src/workspace/workspacePrewarm.ts).
3. [`src/workspace/bootGraph.ts`](../src/workspace/bootGraph.ts) & [`src/workspace/startupTiming.ts`](../src/workspace/startupTiming.ts) — Lightweight dependency DAG that runs critical startup tasks maximally in parallel, parks background tasks until after first reveal, and logs phase-grouped timing spans.
4. [`src/workspace/earthWorkspaceResources.ts`](../src/workspace/earthWorkspaceResources.ts) — Shared lifecycle owner for the `GPUDevice`, `EarthScore` instance, decoded terrain cache, and `planetaryPointCache`.

### B. Landing Hero & Editorial (`src/hero/`)

5. [`src/hero/BridgeHero.tsx`](../src/hero/BridgeHero.tsx) & [`src/hero/bridgeScene.ts`](../src/hero/bridgeScene.ts) — Full-screen WebGPU hero canvas driving the Mars→Earth entry vista, gravitational black-hole scroll transition ([`blackHoleLens.ts`](../src/hero/blackHoleLens.ts)), HDR stardust title/CTA ([`constellationTitle.ts`](../src/hero/constellationTitle.ts)), and mirrored Moon→Earth closing vista. Pauses at 0% GPU while the reader is inside the pitch-black editorial interior.
6. [`src/hero/LandingEditorial.tsx`](../src/hero/LandingEditorial.tsx) — The editorial interior mounted inside the event horizon:
   - [`AtlasSection.tsx`](../src/hero/AtlasSection.tsx) — Live Equal Earth analogue map running real WGSL queries on the resident `EarthScore` dataset, with rotatable central meridian (`lonShift`), a gliding peak-tracking optical loupe (`peakLoupe`), Base UI segmented criteria toggles, and `NumberFlow` coordinate readouts ([`editorialUi.tsx`](../src/hero/editorialUi.tsx)).
   - [`CopilotSection.tsx`](../src/hero/CopilotSection.tsx) — Interactive preview of the upcoming plain-language shader assistant trace and WGSL diff.
   - [`CrewSection.tsx`](../src/hero/CrewSection.tsx) & [`CrewPortraitStage.tsx`](../src/hero/CrewPortraitStage.tsx) — Team showcase with stylized spaghettifying astronaut portraits and shared copy/data in [`editorialData.ts`](../src/hero/editorialData.ts).

### C. Workspace UI & Embedded Monaco Workbench

7. [`src/workspace/SharedSkyWorkspace.tsx`](../src/workspace/SharedSkyWorkspace.tsx) — Top-level `/find` UI shell: body switcher (Earth / Moon / Mars), globe vs. flat-map projection toggle, Moon/Mars point picker & copy/insert popover, shader status/error display, and layout hosting both the 3D canvas and the editor.
8. [`src/workspace/useEarthWorkspace.ts`](../src/workspace/useEarthWorkspace.ts) — **The bridge hook** connecting React UI state to `SurfaceRenderer`, `SolarScene`, `EarthScore`, and `planetaryShaderAnalysis`. Start here to understand every command the UI can send to the engine.
9. [`src/workspace/shaderProject.ts`](../src/workspace/shaderProject.ts) — Multi-file WGSL project model persisted to IndexedDB (`score.wgsl`, helper files, and built-in examples like `hello-world.wgsl` and `comparisonExamples.ts`), plus line-offset mapping (`assembleShaderProject`, `findShaderLocation`).
10. [`src/workspace/WgslEditor.tsx`](../src/workspace/WgslEditor.tsx) & [`src/workspace/shaderWorkbench.ts`](../src/workspace/shaderWorkbench.ts) — Embedded `@codingame/monaco-vscode-api` workbench (multi-group split tabs, custom preview panes in [`shaderPreviewEditor.ts`](../src/workspace/shaderPreviewEditor.ts), Vim mode toggle, project actions in [`registerShaderProjectActions.ts`](../src/workspace/registerShaderProjectActions.ts), and live diagnostics/completions from [`wgslLanguageServer.ts`](../src/workspace/wgslLanguageServer.ts)).

### D. Planetary Sampling & WGSL Prelude

11. [`src/earthIndexApi.ts`](../src/earthIndexApi.ts) — ConnectRPC point sampling (`samplePoint`) and user-facing error messages (`friendlyApiError`). Callers can also build Earth scoring queries directly with [`buildEarthQuery`](../src/earth-score/README.md#build-a-criteria-query).
12. [`src/workspace/planetaryPointCache.ts`](../src/workspace/planetaryPointCache.ts) — Coordinate canonicalization and in-memory cache for Moon/Mars samples.
13. [`src/workspace/planetaryShaderAnalysis.ts`](../src/workspace/planetaryShaderAnalysis.ts) — Static analyzer that parses `moon_point(lat, lon)` / `mars_point(lat, lon)` calls out of user WGSL so they can be fetched before GPU compilation.
14. [`src/earth-score/planetShaderSchema.ts`](../src/earth-score/planetShaderSchema.ts) & [`src/earth-score/custom-shader.ts`](../src/earth-score/custom-shader.ts) — Defines the `EarthCell`, `MoonPoint`, and `MarsPoint` WGSL structs, generates the editor prelude (`SCORE_SHADER_PRELUDE`), and lowers `moon_point(...)`/`mars_point(...)` calls into constant structs injected into the compute shader.

### E. Earth Score GPU Compute Engine (`src/earth-score/`)

15. [`src/earth-score/index.ts`](../src/earth-score/index.ts) — Main `EarthScore` class (`load`, `dispatchShader`, `query`, `destroy`). See [`src/earth-score/README.md`](../src/earth-score/README.md) for compute-specific API docs.
16. [`src/earth-score/manifest.ts`](../src/earth-score/manifest.ts) & [`src/earth-score/layout.ts`](../src/earth-score/layout.ts) — 460 MODIS sinusoidal tiles, 36 chunks, 35,550,640 stored addresses, and coordinate decoding tables.
17. [`src/earth-score/decoder-pool.ts`](../src/earth-score/decoder-pool.ts), [`decoder-worker.ts`](../src/earth-score/decoder-worker.ts), [`decode.ts`](../src/earth-score/decode.ts), & [`epb2-gpu.ts`](../src/earth-score/epb2-gpu.ts) — 3–6 worker parallel Zstd WASM decompression plus GPU compute `EPB2 → EPB1` lossless unpacking (reverses per-block zigzag deltas and cross-column temperature residuals directly in VRAM).
18. [`src/earth-score/scoring.ts`](../src/earth-score/scoring.ts) & [`src/earth-score/query.ts`](../src/earth-score/query.ts) — Bit-packed column unpacking WGSL (`sourceCodeWGSL`), quantized `u32` score encoding (`0..65534`, `65535 = SCORE_MISSING`), and CPU/GPU query helpers.

### F. WebGPU 3D Renderer (`src/shader-test/` & `src/workspace/`)

19. [`src/shader-test/renderer.ts`](../src/shader-test/renderer.ts) — `SurfaceRenderer`: owns the frame loop, `prepare`/`settle`/`live` startup phases, pointer/wheel/arcball/flight controls, Earth/Moon/Mars picking, progressive HiDPI DPR-1 → 4-tile DPR-2 settle scheduling, interactive Shift-hover loupe, and auto-tracking `peakLoupe` mode for the landing Atlas.
20. [`src/shader-test/quadtreeLod.ts`](../src/shader-test/quadtreeLod.ts) & [`pipeline-queue.ts`](../src/shader-test/pipeline-queue.ts) — Continuous Distance-Dependent LOD (CDLOD) terrain patch quadtree for Earth/Moon/Mars, plus a priority-ordered deferred pipeline compile queue so non-critical shaders never stall first paint.
21. [`src/workspace/solarScene.ts`](../src/workspace/solarScene.ts), [`solarSystem.ts`](../src/workspace/solarSystem.ts), [`solarCamera.ts`](../src/workspace/solarCamera.ts), [`flightEasing.ts`](../src/workspace/flightEasing.ts) — Real astronomical ephemeris (`astronomy-engine`), Moon/Mars placement in the shared sky, smooth focus flights, and starfield ([`skyMap.ts`](../src/workspace/skyMap.ts)).
22. [`src/shader-test/surface-shader.ts`](../src/shader-test/surface-shader.ts) & [`src/shader-test/shaders/surface.wgsl`](../src/shader-test/shaders/surface.wgsl) — Earth globe and rotatable Equal Earth flat-map shading (`lonShift` central meridian): WGS84 ellipsoid, unified 8K Sentinel-2 + Blue Marble orbital mosaic, GEBCO elevation/bathymetry, worker-decoded `ECT2` terrain ([`terrain-worker.ts`](../src/shader-test/terrain-worker.ts)), GPU terrain mips & pre-baked normals/ridge AO ([`terrain-gpu-mips.ts`](../src/shader-test/terrain-gpu-mips.ts), [`terrain-normals.ts`](../src/shader-test/terrain-normals.ts)), analytical contours ([`contours.ts`](../src/shader-test/contours.ts)), Cox-Munk ocean glint, and score heatmap blending.
23. [`src/shader-test/ecv3.ts`](../src/shader-test/ecv3.ts), [`ecv3-tile-cache.ts`](../src/shader-test/ecv3-tile-cache.ts), [`earth-tiles.ts`](../src/shader-test/earth-tiles.ts), [`src/workspace/planetTiles.ts`](../src/workspace/planetTiles.ts), & [`bc7-gpu.ts`](../src/shader-test/bc7-gpu.ts) — On-demand `ECV3` Hilbert virtual tile streaming from R2 (64 KiB chunk cache, AV1/AVIF decode, smooth tile crossfades, bounded GPU LRU pools) with GPU compute **BC7 Mode 6** RGBA compression (`bc7-encode.wgsl`) for tile atlases, Earth water masks, and hero textures.
24. [`src/workspace/planetTerrain.ts`](../src/workspace/planetTerrain.ts) & [`planetTerrainMesh.ts`](../src/workspace/planetTerrainMesh.ts) — Moon & Mars DEM displacement, normal generation, and CPU picking meshes.
25. [`src/shader-test/computed-scores.ts`](../src/shader-test/computed-scores.ts), [`computed-score-layout.ts`](../src/shader-test/computed-score-layout.ts), & [`score-style.ts`](../src/shader-test/score-style.ts) — Packs `EarthScore` compute buffers into `r16uint` 2D-array texture banks, builds peak-preserving max mip pyramids (so narrow hotspots remain visible when zoomed out), and runs a GPU histogram to auto-calibrate the Magma contrast curve.
26. [`src/shader-test/postprocess.ts`](../src/shader-test/postprocess.ts) & [`motion-blur.ts`](../src/shader-test/motion-blur.ts) — 4× MSAA `rgba16float` HDR resolve, hero backdrop caching, depth-aware camera motion blur, post-motion Earth/Mars Rayleigh atmospheres, separable half-res bloom, ACES tone mapping, crisp world markers, screen-bounded hover reticle, and optical loupe pass.

---

## 5. How a User Shader Runs (End-to-End Lifecycle)

When a user edits WGSL in the workbench and runs it (or auto-runs on edit):

1. **Module Assembly (`shaderProject.ts`):** `selectShaderModule` + `assembleShaderProject` concatenate the active shader tab (and any helper tabs when editing `score.wgsl`) while recording line ranges so compiler diagnostics map back to the exact tab and line number.
2. **Live Editor Intelligence (`wgslLanguageServer.ts`):** While typing, `WgslEditor.tsx` appends the virtual `SCORE_SHADER_PRELUDE` (which declares `EarthCell`, `MoonPoint`, `MarsPoint`, `NO_DATA`, `NO_SCORE`, `has_data`, `moon_point`, `mars_point`) and streams the virtual document to `wgsl-analyzer-web` for instant autocomplete, hover docs, and type checking.
3. **Planetary Point Extraction (`planetaryShaderAnalysis.ts` → `useEarthWorkspace.ts`):** Before GPU compilation, the analyzer locates every constant `moon_point(lat, lon)` and `mars_point(lat, lon)` call. `resolveShaderPoints` deduplicates coordinates and fetches up to 4 in parallel through `planetaryPointCache` → `earthIndexApi.samplePoint`.
4. **Compute Compilation & Dispatch (`EarthScore.dispatchShader`):** `custom-shader.ts` lowers each planetary call into a constant WGSL struct literal, wraps the user's `fn score(cell: EarthCell) -> f32` inside the compute entry point, compiles the pipeline (surfacing any WebGPU `compilationInfo` diagnostics back to Monaco), and dispatches across all 36 chunks. Each cell writes a `u32` score in `0..65534` (or `65535` for `NO_SCORE` / missing).
5. **Texture Packing, Max Mips & Contrast Calibration (`SurfaceRenderer.setComputedScores`):**
   - [`computed-scores.ts`](../src/shader-test/computed-scores.ts) copies the 36 chunk score buffers into `r16uint` 2D-array texture banks indexed by MODIS tile `(h, v)`.
   - A compute pass builds **peak-preserving max mipmaps** so narrow high-scoring valleys or ridges never vanish when viewing the whole planet.
   - A sharded GPU histogram counts the score distribution; [`score-style.ts`](../src/shader-test/score-style.ts) derives auto-contrast bounds for the Magma colormap so both narrow and broad score distributions read clearly.
6. **Live Inspection:** Hovering or clicking Earth reads back the exact cell coordinates, elevation, and computed score for `useEarthWorkspace`'s `inspection` state.

### GPU Data Flow & LLM Analysis Hook Points (Sequence Diagram)

Because Earth's 35.55M cell dataset lives in GPU storage buffers rather than a backend database, an AI assistant / analysis layer retrieves results by hooking into specific CPU↔GPU boundaries:

```mermaid
sequenceDiagram
  autonumber
  actor User as User / Chat Tile
  participant WS as useEarthWorkspace.ts<br/>(React Orchestrator)
  participant API as Earth Index API<br/>(planetaryPointCache.ts)
  participant ES as EarthScore (GPU)<br/>(src/earth-score/)
  participant CS as prepareComputedScores (GPU)<br/>(computed-scores.ts)
  participant SR as SurfaceRenderer (GPU)<br/>(renderer.ts)

  rect rgb(30, 41, 59)
    Note over WS,ES: Startup (once per GPUDevice)
    WS->>ES: loadEarthScore(device, manifestUrl)
    Note right of ES: 3–6× Zstd WASM workers decode 36 EPB2 chunks<br/>→ GPU compute unpacks EPB2→EPB1 (~534 MB)<br/>directly into GPU STORAGE buffers
  end

  rect rgb(23, 37, 84)
    Note over User,SR: Scoring Run (~14 ms warm GPU)
    User->>WS: Edit / run WGSL shader (or LLM tool call)
    WS->>API: Resolve moon_point() / mars_point() calls
    API-->>WS: Typed MoonPoint / MarsPoint samples [Hook C]
    WS->>ES: dispatchShader(wgsl, points)
    Note right of ES: Compute shader unpacks packedInput + lookup,<br/>runs score(cell) across 36 chunks →<br/>writes u32 scores[chunk] (0..65534 | 65535)
    ES-->>WS: Compute submitted
    WS->>SR: setComputedScores(earthScore)
    SR->>CS: prepareComputedScores(device, earthScore)
    Note right of CS: 1. Pack 36 chunks → r16uint 2D-array banks<br/>2. Build peak-preserving max mip pyramid<br/>3. Sharded GPU histogram (65,535 bins)<br/>4. Track per-half-tile peak (920 peaks across 460 tiles)
    CS-->>SR: MAP_READ copy → CPU: { histogram, peaks, bestAddress } [Hook A]
    SR->>SR: ScoreDistribution auto-contrast + render frame
  end

  rect rgb(20, 50, 40)
    Note over User,SR: On-Demand Readbacks (Inspection & LLM Analysis)
    User->>SR: Hover / click Earth cell
    SR->>CS: readComputedScore(site, x, y) (4-byte MAP_READ) [Hook B]
    CS-->>WS: inspection { lat, lon, score, elevation }
    User->>ES: (Future LLM tool) readCells(topKAddresses) [Hook D]
    Note right of ES: Tiny compute pass unpacks 25 EarthCell fields<br/>from packedInput + lookup for N addresses →<br/>small MAP_READ staging buffer (~1–4 KB)
    ES-->>User: Full EarthCell structs for LLM reasoning
  end
```

### Where to Hook for LLM / Analytical Data Retrieval

You do **not** need to duplicate the 534 MB Earth dataset in JavaScript memory or stand up a query database to let an LLM inspect results. Use these four hooks:

| Hook                                                      | What it gives the LLM                                                                                                                                                                                                     | Where it lives                                                                                                                                                 | Cost / Status                                                                                                                                                                                         |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Hook A — Global distribution & top-K hotspots**         | Full 65,535-bin `histogram` (`ScoreDistribution`: valid cell count, quantiles, `atLeast(threshold)`, global `best`) **plus** 920 per-half-tile `peaks` (highest-scoring cell per half MODIS tile across the whole globe). | [`computed-scores.ts`](../src/shader-test/computed-scores.ts) (`prepareComputedScores`, lines 367–385) + [`score-style.ts`](../src/shader-test/score-style.ts) | **Already copied to CPU RAM on every shader run.** Currently only `bestAddress` is returned; returning the sorted top-K peaks (mapped to `lat/lon` via `EarthScore.layout`) adds zero extra GPU work. |
| **Hook B — Single-cell score & pointer inspection**       | Exact score, elevation, and `(lat, lon)` at any specific MODIS cell or under the user's cursor.                                                                                                                           | [`computed-scores.ts`](../src/shader-test/computed-scores.ts) (`readComputedScore`) & `useEarthWorkspace().inspection`                                         | **Exists today** (4-byte GPU→CPU readback).                                                                                                                                                           |
| **Hook C — Moon & Mars measurements**                     | Full typed `MoonPoint` / `MarsPoint` measurements (terrain, thermal, illumination, FeO/Ti/Th composition, radar, TES minerals).                                                                                           | [`planetaryPointCache.ts`](../src/workspace/planetaryPointCache.ts) (`readPoint`) & [`earthIndexApi.ts`](../src/earthIndexApi.ts)                              | **Exists today** (ConnectRPC + client cache).                                                                                                                                                         |
| **Hook D — Raw 25-field `EarthCell` readout for N sites** | All 25 underlying Earth measurements (`slope_mean_deg`, `surface_low_c`, `annual_precip_mm`, etc.) at the top-K hotspots or a clicked point so the LLM can explain _why_ a region scored high or low.                     | New tiny helper on [`EarthScore`](../src/earth-score/index.ts) (e.g. `readCells(addresses)`)                                                                   | **Recommended next addition (~1 ms).** Dispatch a small compute shader over `packedInput` + `lookup` for just the requested `N` addresses and read back a ~1–4 KB staging buffer.                     |

### Quick Reference: What a Scoring Shader Sees

Every user shader implements `fn score(cell: EarthCell) -> f32` and returns a finite score (higher = brighter) or `NO_SCORE` to hide the overlay at that cell:

- **Terrain:** `elevation_median_m`, `slope_mean_deg`, `relief_5km_m`, `relief_21km_m`, `tpi_5km_m`, `tpi_21km_m`
- **Climate & Ground Temp:** `annual_precip_mm`, `coldest_month_air_c`, `warmest_month_air_c`, `surface_day_c`, `surface_night_c`, `surface_mean_c`, `surface_low_c`, `surface_high_c`, `surface_range_c`
- **Land Cover & Geology:** `bare_fraction`, `permanent_snow_ice_fraction`, `permafrost_fraction`, `dominant_lithology_code`
- **Quality Fractions:** `terrain_valid_fraction`, `landcover_valid_fraction`, `permafrost_valid_fraction`, `surface_day_valid_fraction`, `surface_night_valid_fraction`, `surface_paired_valid_fraction`
- **Coordinates:** `latitude_deg`, `longitude_deg`, `grid_x`, `grid_y`
- **Built-ins:** `NO_DATA`, `NO_SCORE`, `has_data(x)`, `moon_point(lat, lon)`, `mars_point(lat, lon)`

---

## 6. How the WebGPU Renderer & Shaders Are Structured

GPU shaders live as standalone `.wgsl` files across three folders: [`src/shader-test/shaders/`](../src/shader-test/shaders/) (25 files), [`src/workspace/shaders/`](../src/workspace/shaders/) (13 files, including `hello-world.wgsl`), and [`src/hero/`](../src/hero/) (4 hero-only effects: `bridge.wgsl`, `blackHole.wgsl`, `constellationTitle.wgsl`, `noise.wgsl`).

- **No inline shader strings or JS scalar templating (for render passes):** TypeScript imports `.wgsl` files via Vite `?raw`, composes shared snippets (`post-uniforms.wgsl`, `color.wgsl`, `reticle.wgsl`) via `joinWgsl(...)` in [`src/shader-test/gpu.ts`](../src/shader-test/gpu.ts), and passes compile-time constants via native WGSL `override` constants. (Only dynamically generated user-scoring / unpack compute shaders in `src/earth-score/` assemble WGSL strings.)
- **Startup Latency & Deferred Pipelines:** [`BootGraph`](../src/workspace/bootGraph.ts) orchestrates startup across `prepare` → `settle` → `live` render phases so the loading screen lifts on the first settled, complete frame. Non-essential pipelines (BC7 encoder, optical loupe, motion blur, small-planet shaders) compile asynchronously through [`pipeline-queue.ts`](../src/shader-test/pipeline-queue.ts) without blocking initial reveal.
- **Reverse-Z, CDLOD & HDR 4× MSAA:** Earth, Moon, and Mars render using CDLOD quadtree patches ([`quadtreeLod.ts`](../src/shader-test/quadtreeLod.ts)) into a 4× MSAA `rgba16float` HDR target with reverse-Z depth (`1.0` near → `0.0` far, infinite far plane), eliminating depth z-fighting across astronomical distances.
- **Progressive HiDPI Rendering:** While dragging, zooming, or flying between worlds, the workspace renders at DPR 1 for smooth frame pacing. Once the camera settles, it refines the still frame across **4 DPR-2 scissor tiles** so terrain, contours, and coastlines snap to full retina sharpness without stalling interaction.
- **Rotatable Equal Earth & Peak Loupe:** [`surface.wgsl`](../src/shader-test/shaders/surface.wgsl) accepts a `lonShift` central-meridian uniform that smoothly scrolls continents, terrain, and score tiles horizontally inside Equal Earth's fixed silhouette without moving its edges. The landing Atlas uses this alongside `SurfaceRenderer`'s `peakLoupe` mode to glide the GPU optical magnifying loupe onto each shader's #1 match.
- **On-Demand `ECV3` Tile Streaming & GPU BC7:** Zooming in streams Hilbert-ordered AV1/AVIF `ECV3` packs from R2 through a 64 KiB range cache ([`ecv3-tile-cache.ts`](../src/shader-test/ecv3-tile-cache.ts)), encodes tiles on-GPU to BC7 Mode 6 ([`bc7-gpu.ts`](../src/shader-test/bc7-gpu.ts)), and crossfades them into bounded LRU GPU texture pools.
- **Post-Processing Pipeline:**
  1. Depth-aware camera motion blur (switches to a cheap 1× uniform resolve fast path when the camera is still).
  2. Post-motion Rayleigh atmospheres for Earth and Mars (applied _after_ motion blur so the planetary limb stays crisp).
  3. Half-resolution thresholded separable bloom.
  4. Unified ACES tone mapping ([`shaders/color.wgsl`](../src/shader-test/shaders/color.wgsl)), crisp world markers, screen-bounded hover reticle ([`shaders/reticle.wgsl`](../src/shader-test/shaders/reticle.wgsl)), and optical loupe ([`shaders/loupe.wgsl`](../src/shader-test/shaders/loupe.wgsl)).

---

## 7. Where to Plug In New Features (Without Touching the 3D Engine)

Most product work does **not** require modifying `src/shader-test/` or `src/earth-score/`. Treat `useEarthWorkspace` as the clean boundary between React UI and the GPU engine.

### Adding UI Controls, Presets, or Inspection Panels

- **Where:** [`src/workspace/SharedSkyWorkspace.tsx`](../src/workspace/SharedSkyWorkspace.tsx) and new sibling components/CSS in `src/workspace/`.
- **Available state & commands from `useEarthWorkspace`:**
  - **State:** `ready`, `busy`, `status`, `error`, `inspection` (`{ latitude, longitude, score, elevation }`), `shaderActive`, `shaderPartial`, `shaderDiagnostics`, `shaderSource`, `worldSettled`.
  - **Commands:** `focus('earth' | 'moon' | 'mars')`, `setProjection('globe' | 'plane')`, `place({ body, latitude, longitude })`, `freezePoint(ref, signal)`, `runShader(source)`, `cancelShader()`, `retry()`.

### Building an AI Assistant / Chatbot as a Movable Monaco Tile

The workspace already embeds the 3D globe preview as a movable, splittable, dockable Monaco tab using a custom `EditorInput` + `EditorPane` ([`src/workspace/shaderPreviewEditor.ts`](../src/workspace/shaderPreviewEditor.ts)) managed by [`src/workspace/shaderWorkbench.ts`](../src/workspace/shaderWorkbench.ts). Implementing the chatbot using **that exact same pattern** gives you drag-and-drop docking, split panes, tab stacking, resizing, and layout persistence for free:

1. **How the hosted-React Monaco tile pattern works:**
   - Register a singleton `EditorInput` + `EditorPane` (following `ShaderPreviewInput` / `ShaderPreviewPane` in [`shaderPreviewEditor.ts`](../src/workspace/shaderPreviewEditor.ts), or generalizing it into a reusable React host pane).
   - Mount the React chat component via `createPortal` into a stable host `<div>` owned by [`shaderWorkbench.ts`](../src/workspace/shaderWorkbench.ts).
   - When the chat tab is dragged to a new split group or temporarily hidden behind another tab, `shaderWorkbench.ts` moves the DOM host with `Element.moveBefore` (and parks hidden hosts in its hidden `parking` container). That keeps the React subtree mounted — so **in-flight LLM streams, chat history, and scroll position survive tab switches and tile drags**.
   - Extend `LayoutTab` in [`shaderWorkbench.ts`](../src/workspace/shaderWorkbench.ts) (currently `string | { previewFileId: string }`) with a chat tab variant so the user's chosen dock position persists in `localStorage`.
   - **Focus / keybinding detail:** Ensure the chat composer `<textarea>` stops propagation of editor-wide shortcuts as needed so typing or pressing Enter/Backspace/arrows inside the chat tile never triggers workbench commands.
2. **Rich context you already have on the client:**
   - The active shader project files (`files`, `activeFileId` from [`shaderProject.ts`](../src/workspace/shaderProject.ts)).
   - The exact WGSL API schema (`SCORE_SHADER_FIELDS` in [`custom-shader.ts`](../src/earth-score/custom-shader.ts) and Moon/Mars fields in [`planetShaderSchema.ts`](../src/earth-score/planetShaderSchema.ts)) — pass a compact summary in the system prompt so the model never hallucinates field names.
   - Current `shaderDiagnostics` (compile/analyzer errors) — feed these back to the assistant so it can auto-fix invalid WGSL in a tool loop.
   - Current Earth `inspection`, active Moon/Mars reference points, and (via Hooks A & D above) global score statistics, top-K hotspots, and unpacked `EarthCell` measurements.
3. **Natural tool calls the assistant can invoke on the client:**
   - `read_shader_files` / `update_shader_file` / `create_shader_tab` → wire straight into the `project` state + `WgslEditor` `onChange` / `onRun`.
   - `sample_planetary_point(body, lat, lon)` → call `readPoint` via [`earthWorkspaceResources.ts`](../src/workspace/earthWorkspaceResources.ts) / [`planetaryPointCache.ts`](../src/workspace/planetaryPointCache.ts) (reuses the cache and ConnectRPC client).
   - `get_score_summary` / `read_top_sites` / `inspect_earth_cells` → pull from Hooks A, B, and D above.
   - `focus_body(body)` / `set_projection(mode)` / `place_reference_point(...)` → call the `useEarthWorkspace` commands directly.
4. **Where LLM calls should go:** Keep provider API keys off the frontend. Point the chat tile at a lightweight backend or Cloudflare Worker proxy that streams LLM responses/tool calls, while keeping all Earth scoring execution 100% client-side on WebGPU.

### Extending Data Layers or Adding New Metrics

- **Using existing data (fast, zero pipeline work):** Everything in `EarthCell` (25 fields + coordinates), `MoonPoint`, and `MarsPoint` is immediately available in WGSL today — you can build presets, multi-site comparisons, weighted similarity formulas, or domain-specific templates purely in TypeScript/WGSL.
- **Adding brand-new Earth columns or ML embeddings (offline pipeline work):** Because Earth data is shipped as a content-addressed frozen bundle, adding a new raster column or embedding layer requires updating the offline data builders in [`scripts/`](../scripts/), publishing a new immutable release to Cloudflare R2/Pages, and updating [`cdn/pinned-release.json`](../cdn/pinned-release.json) + `SCORE_SHADER_FIELDS`. Note that high-resolution satellite imagery (e.g., Sentinel-2 / visual similarity search) is not part of the 4 km GPU dataset and would belong either in an external retrieval service or an on-demand tile lookup for top-ranked candidate regions.

---

## 8. Key Invariants & Common Gotchas

Keep these five rules in mind when making changes:

1. **Keep CPU test helpers separate from `.wgsl?raw` imports.**
   `npm run test:shader` runs directly under `node --test` (not through Vite), so Node cannot load Vite `?raw` asset imports. Any module imported by `tests/` — such as [`geometry.ts`](../src/shader-test/geometry.ts), [`contours.ts`](../src/shader-test/contours.ts), [`score-style.ts`](../src/shader-test/score-style.ts), [`computed-score-layout.ts`](../src/shader-test/computed-score-layout.ts), [`quadtreeLod.ts`](../src/shader-test/quadtreeLod.ts), [`ecv3.ts`](../src/shader-test/ecv3.ts), [`ecv3-tile-cache.ts`](../src/shader-test/ecv3-tile-cache.ts), [`pipeline-queue.ts`](../src/shader-test/pipeline-queue.ts), [`virtual-tiles.ts`](../src/shader-test/virtual-tiles.ts), [`planetTerrainMesh.ts`](../src/workspace/planetTerrainMesh.ts), and [`bootGraph.ts`](../src/workspace/bootGraph.ts) — must remain pure TypeScript with **no static `.wgsl?raw` imports**.
2. **Serialize `EarthScore.dispatchShader` and `SurfaceRenderer.setComputedScores`.**
   `EarthScore` reuses a single set of GPU output score buffers across queries. Never dispatch two scoring runs concurrently on the same `EarthScore` instance; use `world.publish(...)` (in [`earthWorkspaceResources.ts`](../src/workspace/earthWorkspaceResources.ts)) or `useEarthWorkspace.ts`'s cancellation/queue logic to serialize them.
3. **Never assume a `GPUDevice` lives forever.**
   `SurfaceRenderer` and `EarthScore` share one `GPUDevice` via [`surface-device.ts`](../src/shader-test/surface-device.ts) and [`earthWorkspaceResources.ts`](../src/workspace/earthWorkspaceResources.ts). If WebGPU triggers a device loss, resources are recreated cleanly — do not stash raw `GPUBuffer` or `GPUTexture` handles in module-level globals.
4. **Formatting is enforced on commit (`prek` + Biome + Ruff).**
   [`biome.json`](../biome.json) formats TS/TSX/JS/MJS/CSS/JSON/HTML/Markdown (2 spaces, single quotes, no semicolons, trailing commas, 120-char line width), while ESLint remains the linter. Run `npm run format` or let `prek` catch issues before committing.
5. **Do not hand-edit generated or build artifacts.**
   Files under `vendor/earth-index/`, `dist/`, `dist-pages/`, and `public/compute-data/` are generated/hydrated outputs. Update their source schemas or scripts instead.
