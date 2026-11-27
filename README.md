# EPUB Studio — Digital Publishing Pipeline

A general-purpose digital publishing system that transforms raw PDF OCR manuscripts into standards-compliant reflowable EPUB 3 publications using deterministic preprocessing, pure Pandoc Markdown serialization, and verifiable quality gates.

Powered by **Mistral OCR**, **OpenRouter**, **Pandoc 3.x**, **WeasyPrint**, and **EPUBCheck**.

---

## Key Features

- **Deterministic Preprocessing (`processor.py`)**:
  - Statistical running header/footer elimination (>30% page occurrence with masked digits) and standalone page-number removal.
  - Static printed Table of Contents stripping.
  - Line-break de-hyphenation (preserving suspended hyphens) and cross-page paragraph merging.
  - Embedded PDF outline extraction via `pdftohtml -xml`.
- **Canonical Semantic Model & Pure Markdown (`models.py`, `agents.py`)**:
  - Lossless, sequence-preserving recipe parsing (unitless ingredients, short steps, and multi-paragraph recipes stay intact in original order).
  - Native Pandoc fenced divs (`::: {.recipe-container}`, `::: {.heading-group}`, `::: {.table-container}`) and Markdown pipe tables without raw HTML injection.
  - Clean `alt` attributes for uncaptioned figures and automatic cover image generation from PDF page 1.
  - Single-pass heading outline normalization via `DocumentAnalystAgent` and terminology-consistent `TranslatorAgent` with length-anomaly checks and failure reporting.
- **Verifiable Quality Gates (`quality.py`, `renderer.py`)**:
  - **Content Coverage & Reading Order Gate**: Extracts body text directly from the packaged EPUB and checks word-multiset coverage and token sequence order against the cleaned source.
  - **Numerical Integrity Gate**: Verifies temperatures, percentages, and quantities directly against the final EPUB text (including translated books).
  - **Real EPUB Visual Review**: Unpacks the generated EPUB, renders diverse sample chapters (intro, recipes/tables, figures) via WeasyPrint + `pdftoppm`, and inspects them alongside source PDF pages.
  - **EPUBCheck Validation**: Validates final EPUB3 compliance.
  - **API Budget Enforcement**: `OpenRouterClient` enforces `max_budget_usd` before requests.
- **5 Typography Profiles (`profiles/*.css`, `orchestrator.py`)**:
  - `cookbook`, `general`, `novel`, `technical`, `compact`, with dynamic Art Director overrides (`line_height`, `font_scale`, `accent_color`) compiled directly into the packaged EPUB stylesheet.
- **Task-Accurate Rework & Locking (`main.py`)**:
  - Tasks store `source_hash` in `history.json` with thread-safe atomic writes so rework always reloads the exact source OCR.

---

## Quick Start

```bash
cp .env.example .env
docker compose up -d --build
```

Web UI: `http://localhost:5002`

---

## Regression Testing

```bash
docker compose exec pdf2epub python3 -m unittest discover -s tests -v
```
