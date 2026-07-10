# Usage guide

## Launching the GUI

No terminal required after installing:

- **macOS** — `./install.sh` installs `/Applications/Image Cropper.app`
  (rebuild with `make app-lite install-app`). A fully self-contained bundle
  (no venv needed) is `make app install-app`.
- **Windows** — `.\install.ps1` adds an **Image Cropper** Start Menu shortcut
  using the windowed `image-cropper-gui.exe` (no console flash).

From a shell: `./launch_gui.sh` / `.\launch_gui.bat`, or `image-cropper` on
PATH.

---

## pipeline.sh — end-to-end

```
SITSI_COOKIE="…" ./pipeline.sh [options]
```

| Option | Effect |
|---|---|
| _(none)_ | Download from sortitoutsi queue, then process |
| `--skip-download` | Skip download; read from `input/` |
| `--input <dir>` | Use a custom input directory (implies `--skip-download`) |
| `-h / --help` | Print usage |

The pipeline:
1. Creates a throwaway venv in `tmp_pipeline/.venv`, installs `requirements.txt`
2. Runs all 7 steps in sequence
3. Writes final PNGs to `output/final/`
4. Removes `tmp_pipeline/` and the downloaded `input/` on exit (success or failure)

---

## Step scripts (standalone)

All scripts default to `output/<stage>/` when run without arguments.

### download_queue.py

Downloads up to 50 pending source images from the sortitoutsi.net submission queue.

```bash
SITSI_COOKIE="sortitoutsi_session=…; cf_clearance=…" python -m image_cropper.pipeline.download_queue
# collection mode:
SITSI_COOKIE="…" python -m image_cropper.pipeline.download_queue \
    --collection https://sortitoutsi.net/graphics/submissions/collection/59843
```

Output: `input/<alt-name>.<ext>` plus a `<alt-name>.sitsi.json` sidecar that
records the submission id (so `submit_cutout` can post the finished cutout back
without you re-entering it).

#### The `SITSI_COOKIE` cookie

sortitoutsi.net is behind **Cloudflare bot management**. A plain HTTP client
that trips the challenge gets a `403` "Just a moment…" page; the tools detect
this and print an actionable error rather than silently finding nothing.

To get a cookie that works:

1. Log in to sortitoutsi.net in your browser.
2. Open DevTools → Application → Cookies → `sortitoutsi.net`.
3. Copy the **full** cookie header — it must include `cf_clearance` alongside
   the session cookie, e.g.
   `SITSI_COOKIE="sortitoutsi_session=…; cf_clearance=…"`.
4. Because Cloudflare binds `cf_clearance` to the browser that solved the
   challenge, also set `SITSI_USER_AGENT` to that browser's exact User-Agent.

Shortcut: if you paste a single bare value (no `name=`), it is automatically
wrapped as `sortitoutsi_session=<value>`.

---

### align.py

Rotates images so both eyes land on the same horizontal line.

```bash
python align.py [input_dir] [output_dir] [--debug]
```

| Argument | Default |
|---|---|
| `input_dir` | `input/` |
| `output_dir` | `output/aligned/` |
| `--debug` | Write annotated debug overlays to `<output_dir>/debug/` |

Detector cascade: MediaPipe Iris → MediaPipe Eye Contour → dlib 68-point → OpenCV Haar.

Images where no eyes are detected are skipped (a warning is printed).

---

### crop_source.py

Detects the face and crops to include head, hair, and shoulders.
Minimum output size: 500×500 px; no downscaling.

```bash
python crop_source.py [input_dir] [output_dir]
```

| Argument | Default |
|---|---|
| `input_dir` | `input/` |
| `output_dir` | `output/cropped/` |

Detector cascade: MediaPipe BlazeFace → OpenCV Haar cascade.

Padding constants (relative to face height):

| Constant | Value | Meaning |
|---|---|---|
| `HAIR_PADDING_FACTOR` | 1.1× | Space above top of face (covers tall hair) |
| `SHOULDER_PADDING_FACTOR` | 0.8× | Space below chin |
| `SIDE_PADDING_FACTOR` | 0.35× | Horizontal margin on each side |

---

### remove_background.py

Removes the background, producing a transparent-background PNG.
Uses a two-model BiRefNet ensemble with optional flip TTA and guided-filter
edge refinement. This is the slowest step.

```bash
python remove_background.py [--input DIR] [--output DIR] [options]
```

| Flag | Default | Description |
|---|---|---|
| `--input` | `output/cropped/` | Input directory |
| `--output` | `output/transparent/` | Output directory |
| `--device` | `auto` | `auto` \| `mps` \| `cuda` \| `cpu` |
| `--no-tta` | — | Disable horizontal-flip test-time augmentation |
| `--no-ensemble` | — | Use only matting model (skip salient model) |
| `--no-refine` | — | Disable guided-filter edge refinement |
| `--refine-radius` | `4` | Guided-filter radius (px) |
| `--refine-eps` | `1e-4` | Guided-filter regularisation |
| `--input-size` | `2048` | Model input resolution (lower if OOM) |
| `--limit N` | `0` (all) | Process only first N images |
| `--overwrite` | — | Re-process even if output exists |

Tips:
- On Apple Silicon, `auto` selects MPS. If you hit memory errors, try
  `--input-size 1024`.
- `--no-ensemble` halves the number of model passes; quality drops slightly
  but throughput doubles.

---

### crop_cutout.py

Crops a transparent-background image to an exact 250×250 portrait: top of
head (from alpha channel) through shirt neckline, face horizontally centered.

```bash
python crop_cutout.py [input] [output]
```

`input` can be a file or directory; `output` can be a file or directory.

| Argument | Default |
|---|---|
| `input` | `input/` |
| `output` | `output/portrait/` (directory mode) |

Images without enough pixels below the chin to show a shirt are skipped.

Detector cascade: MediaPipe Face Landmarker → dlib 68-point.

---

### deglow.py

Removes the bright fringe ("glow" or "halo") that forms at alpha edges when a
subject was photographed against a light background.

```bash
python deglow.py <input> [output] [--strength N] [--radius N] [--overwrite]
```

| Argument | Default | Description |
|---|---|---|
| `input` | _(required)_ | PNG/WebP file or directory |
| `output` | `<input_dir>_dg/` | Output file or directory |
| `--strength` | `1.0` | Global multiplier (0 = off, 2 = aggressive) |
| `--radius` | `8` | Max fringe radius in pixels |
| `--overwrite` | — | Re-process existing outputs |

Strength is automatically adjusted per pixel based on anchor luminance: dark
hair gets maximum correction, blond/pale subjects get a gentler touch.

---

### finalize_cutout.py

Centers the non-transparent content of a cutout PNG onto a fresh 250×250
transparent canvas. Crops the tight bounding box, scales down if larger than
250×250, then pastes it centered.

```bash
python finalize_cutout.py <input> [output]
```

`input` can be a single PNG or a directory of PNGs.

| Argument | Default |
|---|---|
| `input` | _(required)_ |
| `output` | `<input_dir>_finalized/` (directory) or `<stem>_final.png` (file) |

Fully transparent images are skipped.

---

### submit_cutout.py

Uploads a finished cutout back to sortitoutsi.net as a response to its source
submission.

```bash
SITSI_COOKIE="…" python -m image_cropper.pipeline.submit_cutout output/final/<name>_final.png
```

The submission id is read from the `.sitsi.json` sidecar written at download
time (or pass `--submission-id N`). Requires `SITSI_COOKIE` (see
[the cookie notes above](#the-sitsi_cookie-cookie)).

---

## Testing

```bash
make test        # fast, offline: unit + HTTP-mocked sitsi + pytest-qt GUI
make test-ml     # opt-in: mediapipe/dlib pipeline smoke tests (-m ml)
make test-live   # opt-in: read-only GET checks vs sortitoutsi.net (needs SITSI_COOKIE)
make coverage    # offline suite with coverage report
make check       # ruff + mypy + make test (CI gate)
```

`make test-live` never mutates the site — an autouse guard blocks every
non-GET verb. Regenerate the sanitized HTML test fixtures with
`scripts/capture_sitsi_fixtures.py` (GET-only; aborts if the cookie would leak).
