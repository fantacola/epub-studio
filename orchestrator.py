"""
Publishing Director: Linear, Deterministic PDF-to-EPUB3 Pipeline.
Runs preprocessing, canonical document structuring, chapter/H1 normalization,
optional translation, Pandoc EPUB3 build, strict quality gates, and E-Reader previews.
"""
import re
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PIL import Image

from agents import (
    StructuralEditorAgent,
    TranslatorAgent,
    normalize_document_structure,
)
from models import (
    CanonicalDocument,
    DesignSpecification,
    PublicationMetadata,
    QualityFinding,
    Severity,
)
from openrouter import OpenRouterClient
from processor import extract_pdf_outline, extract_pdf_text_layer, preprocess_pages_with_report
from quality import QualityGateEvaluator
from renderer import VisualRenderer


def sanitize_markdown_for_epub(md_text: str) -> str:
    """
    Ensures Pandoc Markdown and fenced divs (:::) are balanced and free of
    cut-off trailing HTML fragments or translator meta-notes.
    """
    # 1. Strip cut-off/unclosed tags at the end of lines
    md_text = re.sub(r'<[a-zA-Z0-9_-]+(?:\s+[^>]*)?$', '', md_text, flags=re.MULTILINE)

    # 2. Balance Pandoc fenced divs
    lines = md_text.splitlines()
    open_fences = 0
    balanced_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("::: {") or stripped.startswith(":::.") or (
            stripped.startswith(":::") and len(stripped) > 3 and stripped != ":::"
        ):
            open_fences += 1
            balanced_lines.append(line)
        elif stripped == ":::":
            if open_fences > 0:
                open_fences -= 1
                balanced_lines.append(line)
        else:
            balanced_lines.append(line)

    while open_fences > 0:
        balanced_lines.append(":::")
        open_fences -= 1

    balanced_text = "\n".join(balanced_lines)

    # 3. Strip any residual translator meta-notes
    balanced_text = re.sub(
        r'^\s*\*?(?:Anmerkung des Übersetzers|Hinweis des Übersetzers|Translator\'?s note):?.*?\*?\s*$',
        '',
        balanced_text,
        flags=re.MULTILINE | re.IGNORECASE,
    )

    return balanced_text


def compile_book_css(base_css_path: Optional[Path], design: DesignSpecification, out_css_path: Path) -> Path:
    """
    Compiles the active profile stylesheet together with DesignSpecification overrides
    (line_height, relative font_scale when meaningful, and validated hex accent_color).
    """
    base_css = ""
    if base_css_path and base_css_path.exists():
        base_css = base_css_path.read_text(encoding="utf-8")

    overrides = [
        "\n/* Typography Overrides */",
        "body {",
        f"    line-height: {design.line_height:.2f};",
    ]
    if abs(design.font_scale - 1.0) >= 0.03:
        overrides.append(f"    font-size: {design.font_scale:.2f}em;")
    overrides.append("}")

    if design.accent_color and re.match(r'^#[0-9a-fA-F]{3,8}$', design.accent_color.strip()):
        color = design.accent_color.strip()
        overrides.append(f"h1, .chapter-title {{ border-bottom-color: {color}; }}")
        overrides.append(f"blockquote, .recipe-note {{ border-left-color: {color}; }}")

    if design.custom_css and design.custom_css.strip():
        overrides.append(design.custom_css.strip())

    out_css_path.write_text(base_css + "\n" + "\n".join(overrides) + "\n", encoding="utf-8")
    return out_css_path


def _prepare_cover_image(pdf_path: Optional[Path], output_dir: Path, work_dir: Path) -> Optional[Path]:
    """
    Generates a cover image from PDF page 1 via pdftoppm + Pillow, or falls back
    to img-0 if present in output_dir.
    """
    cover_dst = work_dir / "cover.jpg"
    if pdf_path and Path(pdf_path).exists():
        cover_tmp = work_dir / "cover_tmp"
        png_path = VisualRenderer.render_pdf_page(Path(pdf_path), 1, cover_tmp, dpi=150)
        if png_path and png_path.exists():
            try:
                with Image.open(png_path) as im:
                    im.convert("RGB").save(cover_dst, "JPEG", quality=88)
                if cover_dst.exists():
                    return cover_dst
            except Exception as e:
                print(f"[Cover] Failed to convert PDF page 1 to JPEG: {e}")

    for candidate in ("img-0.jpeg", "img-0.jpg", "img-0.png"):
        src = output_dir / candidate
        if src.exists():
            try:
                with Image.open(src) as im:
                    im.convert("RGB").save(cover_dst, "JPEG", quality=88)
                if cover_dst.exists():
                    return cover_dst
            except Exception:
                pass
    return None


class PublishingDirector:
    def __init__(
        self,
        mode: str = "fast",
        openrouter_key: Optional[str] = None,
        role_models: Optional[Dict[str, str]] = None,
        max_budget_usd: float = 2.00,
        progress_callback: Optional[Callable[[str, str], None]] = None
    ):
        self.mode = mode.lower()
        self.max_budget_usd = max_budget_usd
        self.client = OpenRouterClient(api_key=openrouter_key, max_budget_usd=max_budget_usd)
        self.progress_callback = progress_callback or (lambda stage, msg: None)

        from openrouter import DEFAULT_ROLES_MODELS
        self.models = dict(DEFAULT_ROLES_MODELS)
        if role_models:
            self.models.update(role_models)

        self.editor = StructuralEditorAgent()
        self.translator = TranslatorAgent(
            client=self.client if self.client.has_key() else None,
            model=self.models.get("editor", "google/gemini-2.5-flash")
        )
        self.review_history: List[Dict[str, Any]] = []

    def log_progress(self, stage: str, message: str):
        self.progress_callback(stage, message)
        print(f"[{stage.upper()}] {message}")

    def execute_publishing_pipeline(
        self,
        ocr_data: Dict[str, Any],
        title: str,
        author: str,
        lang: str,
        output_dir: Path,
        clean_stem: str,
        profile: str = "cookbook",
        profiles_dir: Optional[Path] = None,
        default_css: Optional[Path] = None,
        pdf_path: Optional[Path] = None,
        translate_to: Optional[str] = "none"
    ) -> Dict[str, Any]:
        """
        Executes the linear 5-stage publishing pipeline:
        1. Preprocessing (headers/footers, TOC, de-hyphenation, cross-page merges) & outline/text-layer
        2. Canonical document construction & chapter/H1 normalization
        3. Optional translation with terminology glossary
        4. Pandoc EPUB3 packaging with clean profile CSS & cover
        5. Verification gates (coverage, spine order, numerical frequency, pdftotext, EPUBCheck) & previews
        """
        pages = ocr_data.get("pages", [])
        total_pages = len(pages)
        total_images = sum(len(p.get("images", [])) for p in pages)

        metadata = PublicationMetadata(
            title=title,
            author=author,
            language=lang,
            doc_type=profile,
            created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            total_pages=total_pages,
            total_images=total_images,
            identifier=f"urn:uuid:{uuid.uuid4()}",
        )

        work_dir = Path(tempfile.mkdtemp(prefix="pub_dir_"))

        try:
            # 1. PREPROCESSING & OUTLINE / TEXT-LAYER EXTRACTION
            self.log_progress("analyst", "Vorverarbeitung: Kopf-/Fußzeilen, Silbentrennung & Absatzübergänge bereinigen...")
            cleaned_pages, cleaned_source_text, preproc_report = preprocess_pages_with_report(pages)
            if preproc_report["removed_lines_count"] > 0:
                self.log_progress(
                    "analyst",
                    f"Vorverarbeitung: {preproc_report['removed_lines_count']} Kopf-/Fußzeilen/Seitenzahlen entfernt "
                    f"({preproc_report['removed_word_ratio'] * 100:.1f}% der Wörter).",
                )
            pdf_outline = extract_pdf_outline(pdf_path)
            pdf_layer = extract_pdf_text_layer(pdf_path) if pdf_path else {"has_text_layer": False, "full_text": ""}
            pdf_text_ref = pdf_layer["full_text"] if pdf_layer.get("has_text_layer") else None

            # 2. STRUCTURAL EDITING & CHAPTER NORMALIZATION
            self.log_progress("editor", "Struktur & Fluss: Semantisches Buchmodell und Kapitelhierarchie aufbauen...")
            doc: CanonicalDocument = self.editor.transform_pages_to_canonical(
                cleaned_pages, metadata, already_preprocessed=True
            )
            normalize_document_structure(doc, pdf_outline=pdf_outline)

            # 3. OPTIONAL TRANSLATION
            was_translated = False
            translated_doc_md = None
            translation_findings: List[QualityFinding] = []
            if translate_to and translate_to not in ("none", "original", ""):
                self.log_progress("translator", f"Übersetzung: Übertrage Werk nach '{translate_to}'...")
                doc_md = doc.to_markdown()

                def on_trans_prog(done: int, total: int):
                    self.log_progress("translator", f"Übersetzung: {done}/{total} Abschnitte nach '{translate_to}' übertragen...")

                translated_doc_md, translation_findings = self.translator.translate_markdown(
                    doc_md, target_lang=translate_to, progress_callback=on_trans_prog
                )
                doc.metadata.language = translate_to
                if translate_to == "de" and not doc.metadata.title.endswith("(Deutsch)"):
                    doc.metadata.title = f"{doc.metadata.title} (Deutsch)"
                was_translated = True

            # 4. DESIGN PROFILE & PANDOC EPUB3 BUILD
            selected_profile = profile if profile in ("cookbook", "general", "novel", "technical", "compact") else "cookbook"
            design_spec = DesignSpecification(profile=selected_profile, font_scale=1.0, line_height=1.48)
            doc.design = design_spec

            base_css_file = (profiles_dir / f"{design_spec.profile}.css") if profiles_dir else None
            if not base_css_file or not base_css_file.exists():
                base_css_file = default_css or Path("/app/epub.css")

            final_epub = output_dir / f"{clean_stem}.epub"
            final_md = output_dir / f"{clean_stem}.md"

            for img_f in output_dir.glob("img-*"):
                shutil.copy(img_f, work_dir / img_f.name)

            cover_path = _prepare_cover_image(pdf_path, output_dir, work_dir)

            self.log_progress("production", "EPUB3-Bau: Natives Pandoc-Markdown & Typografie-Stylesheet kompilieren...")
            compiled_css = compile_book_css(base_css_file, doc.design, work_dir / "book.css")
            md_content = translated_doc_md if (was_translated and translated_doc_md) else doc.to_markdown()
            md_content = sanitize_markdown_for_epub(md_content)

            doc_md_path = work_dir / "document.md"
            doc_md_path.write_text(md_content, encoding="utf-8")
            shutil.copy(doc_md_path, final_md)

            pandoc_cmd = [
                "pandoc",
                "--from=markdown-yaml_metadata_block-raw_html",
                "--to=epub3",
                "--toc",
                "--toc-depth=2",
                "--split-level=1",
                f"--metadata=title:{doc.metadata.title}",
                f"--metadata=author:{doc.metadata.author}",
                f"--metadata=lang:{doc.metadata.language}",
                f"--metadata=identifier:{doc.metadata.identifier}",
                f"--metadata=date:{doc.metadata.created_at}",
                f"--css={compiled_css}",
            ]
            if cover_path and cover_path.exists():
                pandoc_cmd.append(f"--epub-cover-image={cover_path}")
            pandoc_cmd.extend(["document.md", "-o", str(final_epub)])

            p_res = subprocess.run(pandoc_cmd, cwd=work_dir, capture_output=True, text=True)
            if p_res.returncode != 0:
                raise RuntimeError(f"Pandoc EPUB-Generierung fehlgeschlagen: {p_res.stderr}")

            # 5. VERIFICATION GATES & REAL E-READER PREVIEW RENDERING
            self.log_progress("proofreader", "Qualitäts-Gate: Abschnittsabdeckung, Spine-Reihenfolge, Zahlen, pdftotext & EPUBCheck prüfen...")
            approved, findings = QualityGateEvaluator.evaluate(
                doc=doc,
                epub_path=final_epub,
                cleaned_source_text=cleaned_source_text,
                was_translated=was_translated,
                pdf_text_layer=pdf_text_ref,
                removed_hf_patterns=preproc_report.get("removed_patterns"),
                preprocessing_report=preproc_report,
            )
            if translation_findings:
                findings.extend(translation_findings)
                doc.findings = findings
                approved = not any(f.severity == Severity.CRITICAL for f in findings)

            self.review_history.append({
                "iteration": 1,
                "approved": approved,
                "findings_count": len(findings),
                "critical_count": sum(1 for f in findings if f.severity == Severity.CRITICAL),
                "major_count": sum(1 for f in findings if f.severity == Severity.MAJOR),
                "minor_count": sum(1 for f in findings if f.severity == Severity.MINOR),
            })

            rendered_page_paths = VisualRenderer.render_epub_samples(
                epub_path=final_epub,
                output_dir=work_dir / "render_preview",
                max_samples=3,
            )
            preview_images: List[str] = []
            if rendered_page_paths:
                previews_dir = output_dir / "previews"
                previews_dir.mkdir(parents=True, exist_ok=True)
                for old_p in previews_dir.glob("preview_page_*.png"):
                    old_p.unlink()
                for i, r_path in enumerate(rendered_page_paths[:3]):
                    dst = previews_dir / f"preview_page_{i + 1}.png"
                    shutil.copy(r_path, dst)
                    preview_images.append(f"previews/{dst.name}")

            epub_size_kb = round(final_epub.stat().st_size / 1024, 1) if final_epub.exists() else 0

            return {
                "approved": approved,
                "title": doc.metadata.title,
                "author": doc.metadata.author,
                "language": doc.metadata.language,
                "profile": doc.design.profile,
                "translated": was_translated,
                "total_pages": doc.metadata.total_pages,
                "total_images": doc.metadata.total_images,
                "size_kb": epub_size_kb,
                "review_iterations": 1,
                "findings": [f.model_dump() for f in doc.findings],
                "review_history": self.review_history,
                "preview_images": preview_images,
                "preprocessing_report": {
                    "removed_lines_count": preproc_report["removed_lines_count"],
                    "removed_patterns": preproc_report["removed_patterns"],
                    "removed_word_ratio": preproc_report["removed_word_ratio"],
                },
                "metrics": self.client.metrics.model_dump() if self.client else None,
            }

        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
