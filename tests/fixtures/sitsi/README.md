# sortitoutsi.net HTML fixtures

Static HTML pages used by the offline test suite (`requests-mock` feeds them
to `SortitoutsiAPI`). They mirror the page structures the scrapers rely on:

| File | Represents |
|---|---|
| `queue_p1.html` | queue page 1 with three source-submission entries |
| `queue_p2.html` | queue page 2 with two entries (pagination tail) |
| `queue_empty.html` | valid queue page with zero entries |
| `queue_anonymous.html` | logged-out queue page (login CTA, no entries) |
| `collection_p1.html` | collection page: data-attribute rows, mixed statuses |
| `collection_anchor_fallback.html` | collection with anchor-only rows (no data attrs) |
| `collection_empty.html` | collection page with zero rows |
| `submit_form.html` | create-submission form (hidden `_token` + file input) |
| `submit_form_missing.html` | page without any upload form |
| `error_500.html` | server error body |

## Provenance & sanitization rules

Fixtures start life as handcrafted snippets and are replaced/augmented with
**sanitized captures of the real site** (see `scripts/capture_sitsi_fixtures.py`):

- every CSRF/`_token` value → `TESTTOKEN`
- logged-in username/account block → `TESTUSER`
- **never** commit session cookies or `Set-Cookie` contents
- the capture script hard-fails if the raw `SITSI_COOKIE` value appears
  anywhere in its output

Keep fixture entries small: three queue entries and a handful of collection
rows are enough to pin parsing, pagination, and filtering behaviour.
