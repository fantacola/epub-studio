# EPUB Studio — Agentic Digital Publishing System

An intelligent, multi-agent digital publishing platform that transforms raw PDF manuscripts into professionally structured, visually appealing, and 100% standards-compliant reflowable EPUB 3 publications.

Powered by **OpenRouter** and **Mistral OCR**, backed by deterministic layout parsing, WeasyPrint E-Reader viewport rendering, and automated **EPUBCheck 4.2.6** validation.

---

## 🌟 Key Features

- **Multi-Agent Publishing Workflow**:
  - **Publishing Director (Orchestrator)**: Manages stages, controls review/rework loops, budget caps, and quality gates.
  - **Document Analyst**: Multimodal agent recognizing complex multi-column reading orders, composite figures/illustrations, and PDF artifacts.
  - **Structural Editor**: Constructs a canonical semantic document model with clean heading hierarchies, ingredients, instructions, and tables.
  - **Art Director & Book Designer**: Adapts tailored typography specifications optimized for E-Ink displays.
  - **AI Literary Translator**: Translates manuscripts naturally into German or other languages while preserving formulas, numbers, units, temperatures, tables, and images.
  - **Proofreader**: Deterministic and LLM-assisted verification of numerical integrity (temperatures like `65 °C`, percentages like `8%`, quantities).
  - **Visual Quality Reviewer**: Inspects rendered screenshots of generated EPUB pages at representative E-Reader viewport sizes (Kindle / KOReader).
- **Quality Gates**:
  - Mandatory technical validation via EPUBCheck 4.2.6.
  - Numerical and structural integrity checks.
  - Critical defects prevent production-ready approval until resolved by the controlled Rework loop.
- **5 Selectable Typography Profiles**:
  - `cookbook`: Specially formatted ingredient lists, recipe containers, and prep instructions.
  - `general`: Clean modern book typography for non-fiction.
  - `novel`: Classic literary serif typography with indented paragraphs.
  - `technical`: Monospace code blocks, clear tabular layouts, and formulas.
  - `compact`: Optimized for smaller screens and dense e-readers.
- **Controlled Iterative Rework Loop**:
  - Automatically resolves detected defects (unclosed XHTML tags, technical filenames in captions, empty headings, spacing issues).
  - Rework without re-running OCR.
- **Homelab & Calibre-Web Integration**:
  - Direct 1-click import into Calibre-Web.
  - Docker Compose ready with Sablier / Caddy reverse proxy support.

---

## 🏗️ Architecture

```
                  ┌───────────────────────────────────────────────┐
                  │       Publishing Director (Orchestrator)      │
                  │   Budget Control, Staging, Rework Loop        │
                  └───────┬───────────────────────────────┬───────┘
                          │                               │
        ┌─────────────────▼──────────────┐ ┌──────────────▼────────────────┐
        │        Document Analyst        │ │       Structural Editor       │
        │ Multimodal Layout & Composite  │ │ Canonical Semantic Document   │
        └─────────────────┬──────────────┘ └──────────────┬────────────────┘
                          │                               │
        ┌─────────────────▼──────────────┐ ┌──────────────▼────────────────┐
        │          Art Director          │ │    EPUB Production Engine     │
        │ Typography & E-Ink Design Spec │ │  Pandoc XHTML, CSS, Packaging │
        └─────────────────┬──────────────┘ └──────────────┬────────────────┘
                          │                               │
        ┌─────────────────▼──────────────┐ ┌──────────────▼────────────────┐
        │          Proofreader           │ │    Visual Quality Reviewer    │
        │ Numerical Integrity & Units    │ │ Multimodal E-Reader Viewports │
        └─────────────────┬──────────────┘ └──────────────┬────────────────┘
                          │                               │
                          └───────────────┬───────────────┘
                                          │
                               ┌──────────▼──────────┐
                               │    Quality Gates    │
                               │ EPUBCheck Validation│
                               └─────────────────────┘
```

---

## 🚀 Quick Start

### 1. Configuration

Copy the example environment file and set your API keys:

```bash
cp .env.example .env
```

Edit `.env`:
```env
MISTRAL_API_KEY=mstrl_...
OPENROUTER_API_KEY=sk-or-v1-...
```

*(Note: The OpenRouter key can also be configured dynamically in the Web UI).*

### 2. Launch with Docker Compose

```bash
docker compose up -d --build
```

The application is accessible on:
- Web UI: `http://localhost:5002` (or via reverse proxy at `https://epub.yourdomain.com`)

---

## 🧪 Regression Testing

Run the included regression test suite:

```bash
docker compose exec pdf2epub python3 /app/tests/test_publishing.py
```

Tests cover:
- Composite illustration detection (Page 7 regression benchmark).
- Recipe ingredient and instruction parsing.
- Numerical integrity (temperatures, percentages, units).
- Technical filename filtering.

---

## 📄 License

MIT License. Designed and maintained for digital publishing and e-reader enthusiasts.
