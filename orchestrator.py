"""
Publishing Director: Deterministic Workflow Orchestrator for Digital Publishing.
Manages stages, coordinates specialized agents, controls review/rework loops,
budget caps, quality gates, Art Director CSS compilation, and EPUB3 packaging.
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
    ArtDirectorAgent,
    DocumentAnalystAgent,
    StructuralEditorAgent,
    TranslatorAgent,
    VisualQualityReviewerAgent,
)
from models import (
    CanonicalDocument,
    DesignSpecification,
    FindingCategory,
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
    cut-off trailing HTML fragments or residual agent/translator meta-notes.
    """
    # 1. Strip cut-off/unclosed tags at the end of lines (e.g. '<li class="ingredient-')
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

    # 3. Filter any residual internal agent commentary lines or translator meta-notes
    agent_comment_patterns = [
        re.compile(
            r'^\s*\*?(?:Vergleichsdemonstration|Beispielabbildung für Rezeptfotografie|Beispiel für Rezeptillustration).*?\*?\s*$',
            re.MULTILINE | re.IGNORECASE,
        ),
        re.compile(
            r'^\s*\*?(?:Anmerkung des Übersetzers|Hinweis des Übersetzers|Translator\'?s note):?.*?\*?\s*$',
            re.MULTILINE | re.IGNORECASE,
        ),
    ]
    for pat in agent_comment_patterns:
        balanced_text = pat.sub('', balanced_text)

    return balanced_text


def compile_book_css(base_css_path: Optional[Path], design: DesignSpecification, out_css_path: Path) -> Path:
    """
    Compiles the active profile stylesheet together with dynamic Art Director overrides
    (line_height, relative font_scale when meaningful, and validated hex accent_color).
    """
    base_css = ""
    if base_css_path and base_css_path.exists():
        base_css = base_css_path.read_text(encoding="utf-8")

    overrides = [
        "\n/* Art Director Overrides */",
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
        mode: str = "professional",  # fast, professional, premium
        openrouter_key: Optional[str] = None,
        role_models: Optional[Dict[str, str]] = None,
        max_budget_usd: float = 2.00,
        progress_callback: Optional[Callable[[str, str], None]] = None
    ):
        self.mode = mode.lower()
        self.max_budget_usd = max_budget_usd
        self.client = OpenRouterClient(api_key=openrouter_key, max_budget_usd=max_budget_usd)
        self.progress_callback = progress_callback or (lambda stage, msg: None)

        from openrouter import DEFAULT_ROLES_MODELS, PREMIUM_ROLES_MODELS
        base_models = PREMIUM_ROLES_MODELS if self.mode == "premium" else DEFAULT_ROLES_MODELS
        self.models = dict(base_models)
        if role_models:
            self.models.update(role_models)

        agent_client = self.client if self.mode != "fast" else None
        self.analyst = DocumentAnalystAgent(client=agent_client, model=self.models.get("analyst", "google/gemini-2.5-flash"))
        self.editor = StructuralEditorAgent(client=agent_client, model=self.models.get("editor", "google/gemini-2.5-flash"))
        self.designer = ArtDirectorAgent(client=agent_client, model=self.models.get("designer", "google/gemini-2.5-flash"))
        self.visual_reviewer = VisualQualityReviewerAgent(client=agent_client, model=self.models.get("reviewer", "google/gemini-2.5-flash"))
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
        Executes the end-to-end publishing pipeline with deterministic preprocessing,
        real EPUB coverage/order verification, real EPUB visual rendering, and honest rework.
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

            # 2. STRUCTURAL EDITING (Canonical Document Model)
            self.log_progress("editor", "Struktur-Editor: Semantisches Zwischenmodell (Canonical Document) erstellen...")
            doc: CanonicalDocument = self.editor.transform_pages_to_canonical(
                cleaned_pages, metadata, already_preprocessed=True
            )

            # 2.1 HEADING OUTLINE NORMALIZATION (uses PDF outline + single LLM heading pass if enabled)
            self.log_progress("analyst", "Dokument-Analyst: Überschriftenhierarchie normalisieren...")
            self.analyst.normalize_heading_outline(doc, pdf_outline=pdf_outline)

            # 2.5 OPTIONAL TRANSLATION STAGE
            was_translated = False
            translated_doc_md = None
            translation_findings: List[QualityFinding] = []
            if translate_to and translate_to not in ("none", "original", ""):
                self.log_progress("translator", f"Literarischer Übersetzer: Übertrage Werk nach '{translate_to}'...")
                doc_md = doc.to_markdown()

                def on_trans_prog(done: int, total: int):
                    self.log_progress("translator", f"Literarischer Übersetzer: {done}/{total} Abschnitte nach '{translate_to}' übertragen...")

                translated_doc_md, translation_findings = self.translator.translate_markdown(
                    doc_md, target_lang=translate_to, progress_callback=on_trans_prog
                )
                doc.metadata.language = translate_to
                if translate_to == "de" and not doc.metadata.title.endswith("(Deutsch)"):
                    doc.metadata.title = f"{doc.metadata.title} (Deutsch)"
                was_translated = True

            # 3. ART DIRECTION & DESIGN SPECIFICATION
            self.log_progress("designer", f"Art Director: Gestaltungs-Spezifikation für Profil '{profile}' festlegen...")
            design_spec = self.designer.determine_design_specification(
                metadata, sample_text=cleaned_source_text[:1500]
            )
            if profile in ("cookbook", "general", "novel", "technical", "compact"):
                design_spec.profile = profile
            doc.design = design_spec

            base_css_file = (profiles_dir / f"{design_spec.profile}.css") if profiles_dir else None
            if not base_css_file or not base_css_file.exists():
                base_css_file = default_css or Path("/app/epub.css")

            max_iterations = 0 if self.mode == "fast" else (2 if self.mode == "premium" else 1)
            iteration = 0
            approved = False
            final_epub = output_dir / f"{clean_stem}.epub"
            final_md = output_dir / f"{clean_stem}.md"

            for img_f in output_dir.glob("img-*"):
                shutil.copy(img_f, work_dir / img_f.name)

            cover_path = _prepare_cover_image(pdf_path, output_dir, work_dir)

            # Prepare up to 2 source PDF pages for visual comparison when available
            pdf_sample_paths: List[Path] = []
            if self.mode != "fast" and pdf_path and Path(pdf_path).exists() and total_pages >= 1:
                pdf_tmp_dir = work_dir / "pdf_samples"
                p1 = VisualRenderer.render_pdf_page(Path(pdf_path), 1, pdf_tmp_dir, dpi=120)
                if p1:
                    pdf_sample_paths.append(p1)
                if total_pages >= 3:
                    mid_page = max(2, total_pages // 2)
                    p_mid = VisualRenderer.render_pdf_page(Path(pdf_path), mid_page, pdf_tmp_dir, dpi=120)
                    if p_mid:
                        pdf_sample_paths.append(p_mid)

            rendered_page_paths: List[Path] = []

            while iteration <= max_iterations:
                self.log_progress("production", f"Produktion (Durchlauf {iteration + 1}): Natives Pandoc-Markdown & EPUB3 bauen...")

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

                # 5. QUALITY GATES (Coverage, Spine Order, Numbers, pdftotext Ground Truth, Structure, EPUBCheck)
                self.log_progress("proofreader", "Korrektorat & Qualitäts-Gates: Abschnittsabdeckung, Spine-Reihenfolge, Zahlen & EPUBCheck prüfen...")
                gate_approved, findings = QualityGateEvaluator.evaluate(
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
                    gate_approved = not any(f.severity == Severity.CRITICAL for f in findings)

                # 6. VISUAL QUALITY REVIEW ON REAL UNPACKED EPUB CHAPTERS
                self.log_progress("reviewer", "Visueller Reviewer: Echte EPUB-Kapitel im E-Reader-Viewport rendern...")
                rendered_page_paths = VisualRenderer.render_epub_samples(
                    epub_path=final_epub,
                    output_dir=work_dir / f"render_iter_{iteration}",
                    max_samples=3,
                )
                if self.mode != "fast" and rendered_page_paths:
                    visual_findings = self.visual_reviewer.inspect_rendered_pages(
                        rendered_page_paths,
                        original_pdf_pages=pdf_sample_paths or None,
                    )
                    findings.extend(visual_findings)
                    doc.findings = findings
                    gate_approved = not any(f.severity == Severity.CRITICAL for f in findings)

                self.review_history.append({
                    "iteration": iteration + 1,
                    "approved": gate_approved,
                    "findings_count": len(findings),
                    "critical_count": sum(1 for f in findings if f.severity == Severity.CRITICAL),
                    "major_count": sum(1 for f in findings if f.severity == Severity.MAJOR),
                    "minor_count": sum(1 for f in findings if f.severity == Severity.MINOR),
                })

                if gate_approved or iteration == max_iterations:
                    approved = gate_approved
                    break

                # 7. HONEST TARGETED REWORK LOOP (only real mutations trigger rebuilds)
                self.log_progress("director", f"Targeted Rework: Prüfe {len(findings)} Befund(e) auf automatisch behebbare Mängel...")
                reworked_anything = False
                for finding in findings:
                    if finding.resolved:
                        continue

                    if finding.category == FindingCategory.IMAGE_CAPTION and finding.affected_block_ids:
                        mutated = False
                        for b_id in finding.affected_block_ids:
                            blk = doc.find_block(b_id)
                            if blk and blk.caption is not None:
                                blk.caption = None
                                mutated = True
                        if mutated:
                            finding.resolved = True
                            finding.resolution_note = "Technischer Dateiname aus Bildunterschrift entfernt."
                            reworked_anything = True

                    elif finding.category == FindingCategory.HEADING_HIERARCHY and finding.affected_block_ids:
                        mutated = False
                        for b_id in finding.affected_block_ids:
                            if doc.remove_block(b_id):
                                mutated = True
                        if mutated:
                            finding.resolved = True
                            finding.resolution_note = "Leere Überschrift entfernt."
                            reworked_anything = True

                    elif finding.category in (FindingCategory.VISUAL_QUALITY, FindingCategory.TYPOGRAPHY):
                        desc_low = finding.description.lower()
                        if ("spacing" in desc_low or "density" in desc_low) and abs(doc.design.line_height - 1.55) > 0.01:
                            doc.design.line_height = 1.55
                            finding.resolved = True
                            finding.resolution_note = "Zeilenabstand für E-Reader auf 1.55 angepasst."
                            reworked_anything = True

                iteration += 1
                if not reworked_anything:
                    break

            # Save sample rendered screenshots for UI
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
                "review_iterations": len(self.review_history),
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
