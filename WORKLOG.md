# Worklog — 23-locale LabelCheck UI

## Goal

Localize the LabelCheck interface across 23 locales, keep the U.S. statutory
`GOVERNMENT WARNING:` text in English, and ship the result to
https://labelcheck.apps.smolkin.org/.

## What shipped

- Interface catalogs in `static/i18n/` for `en`, `es`, `es-MX`, `pt-BR`, `fr`, `de`,
  `it`, `nl`, `ja`, `ko`, `zh-Hans`, `zh-Hant`, `ru`, `uk`, `pl`, `tr`, `ar`, `he`,
  `hi`, `id`, `vi`, `th`, and `my`.
- Server-rendered locale routes (`/ar/`, `/zh-Hant/`, `/my/`, …) with `hreflang` and
  `x-default`, an SVG-globe language switcher, `/sitemap.xml`, `/llms.txt`, and
  `/index.json`.
- RTL layout for Arabic and Hebrew, logical CSS, LTR isolation for ABV/volume and the
  statutory English quote, and Burmese/Thai/Hindi line-height of 1.65.
- Layer-1 capability copy in every locale: the physical U.S. label still needs the
  exact English 27 CFR Part 16 warning.

## Checks

- `ruff check .` and `ruff format --check .`
- `pytest -q` — 71 passed, 8 slow OCR tests deselected
- Catalog parity: identical keys and placeholders across all 23 locales
- Taiwan `zh-Hant` uses 酒類標示 / 合規檢查 / 酒精濃度

## Notes

- The OCR engine still reads English label text. Changing the UI language does not
  change what is checked.
- GitHub repo `msmolkin/labelcheck` is public, so this work stays on
  `i18n/20261225-global-localization` and is not fast-forwarded onto `main`.
