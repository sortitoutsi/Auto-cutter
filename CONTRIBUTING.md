# Contributing

This is a personal tooling project, but contributions are welcome.

## Getting started

```bash
git clone <repo>
cd image-cropper
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running a step manually

Each script is self-contained and can be run independently. See
[docs/USAGE.md](docs/USAGE.md) for all options.

```bash
python align.py input/ output/aligned/ --debug
```

## Changing detection behaviour

The detector cascades in `align.py`, `crop_source.py`, and `crop_cutout.py`
all follow the same pattern: try the best detector first, fall back to
simpler ones. If you want to add or swap a detector, locate the
`detect_*` or `_landmarks_*` functions and slot in your implementation
at the appropriate level.

Padding constants at the top of each file control how much space is left
around the face — adjust them there rather than in the crop math.

## Changing pipeline flow

`pipeline.sh` is a linear Bash script with clearly delimited steps. Add or
remove steps by inserting/deleting the relevant `=== Step N/M ===` block
and updating the step counts in the headings.

## Code style

- Python: follow the style already in the file (no framework required)
- `make check` (ruff + mypy + the offline test suite) must pass before you push

## Testing

Run `make check` before pushing. The suites:

| Command | Marker | Needs |
|---|---|---|
| `make test` | _(default: not network, not ml)_ | nothing beyond `.[dev]` |
| `make test-ml` | `ml` | mediapipe/dlib (full install) |
| `make test-live` | `network` | a valid `SITSI_COOKIE` |

- `network` and `ml` tests are opt-in and excluded from `make test`/CI.
- The live suite is **read-only** — an autouse fixture blocks every mutating
  HTTP verb. Never add a test that POSTs to sortitoutsi.net.
- sortitoutsi tests run offline against sanitized HTML fixtures in
  `tests/fixtures/sitsi/`. Regenerate them with
  `scripts/capture_sitsi_fixtures.py` (GET-only). **Fixture sanitization is
  mandatory**: CSRF/`_token` values → `TESTTOKEN`, usernames → `TESTUSER`,
  and never commit a session cookie or `cf_clearance` value.
- New geometry maths deserves a small unit test (see `tests/test_*_math.py`).

## Reporting issues

Open a GitHub issue with:
- The command you ran
- The error output (truncate model-loading noise)
- A sample image if the bug is image-specific (anonymise if needed)
