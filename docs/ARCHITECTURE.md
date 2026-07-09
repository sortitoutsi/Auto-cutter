# Architecture

## Overview

The pipeline turns raw source images — typically scraped from the
sortitoutsi.net queue — into 250×250 transparent-background portrait PNGs
suitable for Football Manager face packs.

```
[sortitoutsi.net queue]
        │
        ▼
  download_queue.py   →  input/
        │
        ▼
    align.py          →  output/aligned/    (eye-level rotation)
        │
        ▼
  crop_source.py      →  output/cropped/    (head + shoulders bbox)
        │
        ▼
remove_background.py  →  output/transparent/ (RGBA, AI matting)
        │
        ▼
  crop_cutout.py      →  output/portrait/   (250×250 portrait)
        │
        ▼
   deglow.py          →  output/deglowed/   (fringe correction)
        │
        ▼
finalize_cutout.py   →  output/final/      (center on 250×250 canvas)
```

`pipeline.sh` automates all seven steps, manages a throwaway venv, and cleans
up intermediate directories on exit.

---

## Script responsibilities

### download_queue.py

Thin CLI wrapper around `SortitoutsiAPI` (see below). Scrapes the
sortitoutsi.net queue (or a collection) and downloads up to 50 images to
`input/`, each with a `.sitsi.json` sidecar. Authenticates with `SITSI_COOKIE`.

### sortitoutsi integration (`sitsi_client.py`, `sitsi_api.py`)

All interaction with sortitoutsi.net funnels through one place so
authentication, the SSRF allowlist, and Cloudflare handling are enforced once.

- **`sitsi_client.py`** — low-level primitives: `get_session()` (cookie →
  authenticated `requests.Session`, User-Agent overridable via
  `SITSI_USER_AGENT`), URL validators enforcing the host allowlist
  (`sortitoutsi.net`, `www.`, `sortitoutsi.b-cdn.net`),
  `normalize_cookie_string()` (bare value → `sortitoutsi_session=…`), and
  `is_cloudflare_challenge()`.
- **`sitsi_api.py`** — the `SortitoutsiAPI` class: `scrape_queue(filters=…)`,
  `scrape_collection()`, `download_image()`, `download_entries(progress=…)`,
  and `submit_cutout()`. Every GET goes through `_get()`, which raises
  `SitsiAccessError` on a Cloudflare challenge; a 200 page with zero parsed
  entries logs a specific warning instead of failing silently.

**Cloudflare**: the site is bot-managed. A plain client that trips the JS
challenge receives a `403` interstitial, not real HTML — historically parsed to
zero entries and swallowed. The cookie string must therefore include a
browser-issued `cf_clearance` with a matching `SITSI_USER_AGENT`.

**Sidecar format** (`<image>.sitsi.json`): `submission_id`, `person_id`, `alt`,
`status`, `image_type`, `collection_url`, `downloaded_at`.

### submit_cutout.py

Thin CLI wrapper around `SortitoutsiAPI.submit_cutout()`: GETs the create form,
extracts the CSRF `_token` and file field, and POSTs the cutout as multipart.
Success is detected primarily from a redirect to the created submission page.

### align.py

Rotates the image so the eye line is horizontal. The correction angle is
computed from the centroids of the left and right eye landmarks.

Detector cascade (first success wins):
1. **MediaPipe Face Landmarker + iris** — most accurate, requires
   `face_landmarker.task` (auto-downloaded on first run)
2. **MediaPipe Eye Contour fallback** — same model, fewer landmark points
3. **dlib 68-point** — requires `shape_predictor_68_face_landmarks.dat`
   (auto-downloaded, ~100 MB)
4. **OpenCV Haar cascade** — always available, least accurate

### crop_source.py

Detects the face and expands the bounding box with fixed padding multipliers
to include hair and shoulders. A minimum output size of 500×500 px is
enforced; small faces are expanded rather than upscaled.

Detector cascade:
1. **MediaPipe BlazeFace** (short-range TFLite model, auto-downloaded)
2. **OpenCV Haar cascade** — always available

### remove_background.py

The most computationally expensive step. Strategy:

1. Both models run on the letterbox-padded image at 2048×2048
2. Optional horizontal-flip TTA (test-time augmentation) runs each model
   again on the mirrored image and flips the result back
3. The four alpha maps (2 models × 2 orientations) are mean-ensembled
4. The ensembled alpha is bicubic-upscaled to the original image resolution
   after cropping out the letterbox padding
5. A multi-channel guided filter (He et al. 2010) refines alpha edges using
   the original RGB as the guide — this is what gives clean hair edges

**Models**:
- `ZhengPeng7/BiRefNet_HR-matting` — trained for alpha matting, soft edges
- `ZhengPeng7/BiRefNet_HR` — trained for salient object detection, sharp body

Both are loaded from Hugging Face Hub (cached in `~/.cache/huggingface/`).

**Device selection**: auto-detects MPS (Apple Silicon) → CUDA → CPU.
The guided filter deliberately runs on CPU because MPS triggers an IOGPU
shared-memory assertion on macOS.

### crop_cutout.py

Uses face landmarks to find the exact crop box:
- **Top**: first non-transparent row in the alpha channel (actual hair top)
  or, if no alpha, a landmark-extrapolated estimate above the forehead
- **Bottom**: chin landmark + a fixed margin proportional to the head height
  (equivalent to ~10 px at 250 output size)
- **Horizontal**: centered on the face midpoint, wide enough to include ears
  with a small padding factor
- **Square**: the crop box is always square (longer axis wins)

Images where there are fewer than 20 pixels below the chin are skipped; they
don't show enough shirt to make a valid portrait.

Detector cascade:
1. **MediaPipe Face Landmarker** (same model as `align.py`)
2. **dlib 68-point** (same model as `align.py`)

### deglow.py

Semi-transparent alpha-edge pixels often retain light from the original
background ("glow"). The script:

1. Finds the nearest fully-opaque pixel for every fringe pixel using a
   Euclidean distance transform
2. Uses that pixel as a colour anchor
3. Blends each fringe pixel toward its anchor at a strength that scales with
   anchor luminance: dark subjects (black hair) get maximum correction;
   blond / pale subjects get a gentler touch (quadratic ramp)
4. Additionally suppresses excess brightness beyond the blend

### finalize_cutout.py

The final pipeline step. Crops the tight bounding box of non-transparent
pixels, scales down if the content exceeds 250×250, and pastes it centered on
a fresh 250×250 transparent canvas. This ensures the delivered portrait is
pixel-perfectly centered regardless of any slight off-center shifts introduced
by earlier steps.

---

## Data formats

| Stage | Format | Notes |
|---|---|---|
| Input | JPEG / PNG / WebP / BMP / TIFF | Any bit depth; EXIF orientation respected |
| After align | Same as input | Rotated with bicubic resampling |
| After crop_source | Same as input | JPEG quality 95 when saved as JPEG |
| After remove_background | PNG (RGBA) | Lossless, compress level 9 |
| After crop_cutout | PNG (RGBA) | 250×250, LANCZOS resize |
| After deglow | PNG (RGBA) | Fringe-corrected |
| After center | PNG (RGBA) | 250×250, subject centered on transparent canvas — final delivery format |

---

## Fallback strategy

Every detection step has at least two fallbacks so the pipeline degrades
gracefully rather than failing hard. If neither model detects a face, the
image is skipped (printed with `[!]`) and processing continues.

Model weights are downloaded automatically on first run and cached next to
the scripts. They are gitignored so the repository stays lightweight.

---

## Performance

| Step | Typical time per image |
|---|---|
| download | network-bound |
| align | < 1 s |
| crop_source | < 1 s |
| remove_background (MPS, 2048) | 15 – 40 s |
| crop_cutout | < 1 s |
| deglow | < 1 s |
| center | < 1 s |

Background removal dominates. Use `--no-ensemble` or `--input-size 1024` to
trade quality for speed.

---

## GUI modules

The PySide6 GUI is split so the pieces can be tested and imported
independently:

| Module | Contents |
|---|---|
| `gui.py` | `MainWindow` + `main()` (entry point `image_cropper.gui:main`) |
| `gui_common.py` | step/status/image-type constants, `ImageEntry` state |
| `gui_workers.py` | `PipelineWorker`, `SubmitWorker`, `DownloadWorker` (QThreads) |
| `gui_widgets.py` | `ImageCanvas`, `DebugStrip`, `ImageListItem`, `StepRow` |

`gui.py` re-exports the moved classes, so `from image_cropper.gui import
MainWindow, ImageCanvas, DownloadWorker` keeps working. Workers shell out to
`python -m image_cropper.pipeline.<step>` so a crash or GPU-memory leak in one
step can't corrupt the UI process.

---

## Testing

- **Offline (default `make test`)**: pure-math pipeline tests, HTTP-mocked
  `SortitoutsiAPI` tests (`requests-mock` against sanitized fixtures in
  `tests/fixtures/sitsi/`), CLI-wrapper tests, and `pytest-qt` GUI tests
  (`QT_QPA_PLATFORM=offscreen`). No network, no heavy ML.
- **`-m ml`**: mediapipe/dlib pipeline smoke tests (opt-in).
- **`-m network`** (`tests/test_sitsi_live.py`): read-only checks against the
  live site, skipped unless `SITSI_COOKIE` is set; an autouse fixture blocks
  every mutating HTTP verb, so the suite can never write to the site.

CI runs lint+mypy, the offline unit suite, an offscreen GUI job, and the
synthetic-golden benchmark regression.
