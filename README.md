# EPUB Studio — PDF to Reflowable EPUB3 Converter

A clean, verifiable PDF-to-EPUB3 converter focused on zero content loss, smooth page flow, and modern e-reader typography.

Powered by **Mistral OCR**, **Poppler (`pdftotext` / `pdftohtml`)**, **OpenRouter** (optional translation), **Pandoc 3.x**, **WeasyPrint** (previews), and **EPUBCheck**.

---

## Pipeline Overview

1. **Extraction**:
   - **Mistral OCR** (`mistral_ocr`, default) for complex layouts, scans, and tables, or **local digital PDF text layer** (`text_layer`) via `pdftotext` + `pdftohtml` + `pdfimages` at zero API cost.
   - SHA-256 cached results so rebuilds and translations never re-run OCR.
2. **Deterministic Preprocessing (`processor.py`)**:
   - Generic statistical running header/footer removal (>30% page threshold, never strips `#` headings or prose sentences, logs every removed line).
   - Static printed TOC stripping, soft/line-break de-hyphenation, and cross-page paragraph merging.
3. **Structuring & Pagination Flow (`agents.py`, `models.py`)**:
   - Lossless, sequence-preserving recipe parser (`recipe_elements`).
   - Chapter/H1 normalization (`normalize_document_structure`) demotes isolated recipes, lone figures, and short consecutive front-matter sections to H2 so Pandoc `--split-level=1` only starts new files on true chapters.
   - Real `.heading-group` coupling binds headings to their first compact paragraph or ingredient list (`<= 8` items).
   - Pure Pandoc Markdown output (zero raw HTML) with contextual `alt` attributes.
4. **Quality Gates (`quality.py`)**:
   - **OPF Spine Order & Per-Section Coverage**: Checks every heading, spine sequence order (LIS), section word coverage, and missing contiguous paragraphs.
   - **Frequency-Based Numerical Integrity**: Verifies temperatures, percentages, and quantities using `Counter` frequencies against the final EPUB text.
   - **Independent `pdftotext` Ground Truth**: Cross-checks digital PDFs directly against Poppler's raw text layer.
   - **EPUBCheck**: Validates EPUB3 compliance.
5. **Typography (`epub.css`, `profiles/*.css`)**:
   - 5 reflowable profiles (`cookbook`, `general`, `novel`, `technical`, `compact`) with `orphans: 2; widows: 2`, `max-height: 55vh` on images (no lonely full-page graphics), and no forced alignment/hyphens overriding e-reader settings.

---

## Quick Start

```bash
cp .env.example .env
DOCKER_BUILDKIT=0 docker compose up -d --build
```

Web UI: `http://localhost:5002`

---

## Regression Testing

```bash
docker exec pdf2epub python3 -m unittest discover -s tests -v
```
