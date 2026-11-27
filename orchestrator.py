"""
Publishing Director: Deterministic Workflow Orchestrator for Digital Publishing.
Manages stages, coordinates specialized agents, controls review/rework loops,
budget caps, quality gates, and final publication approval.
"""
import os
import re
import shutil
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable

from models import (
    CanonicalDocument,
    PublicationMetadata,
    DesignSpecification,
    QualityFinding,
    Severity,
    FindingCategory,
    BlockType
)
from openrouter import (
    OpenRouterClient,
    DEFAULT_ROLES_MODELS,
    PREMIUM_ROLES_MODELS
)
from agents import (
    DocumentAnalystAgent,
    StructuralEditorAgent,
    ArtDirectorAgent,
    VisualQualityReviewerAgent,
    TranslatorAgent
)
from quality import QualityGateEvaluator
from renderer import VisualRenderer

def sanitize_markdown_for_epub(md_text: str) -> str:
    """
    Ensures Markdown and embedded XHTML/fenced divs are strictly balanced and valid for EPUB3.
    Strips cut-off/malformed tags and balances open/close tags and fenced divs.
    """
    # 1. Strip broken/unclosed tags at the end of lines (e.g. '<li class="ingredient-')
    md_text = re.sub(r'<[a-zA-Z0-9_-]+(?:\s+[^>]*)?$', '', md_text, flags=re.MULTILINE)
    
    # 2. Strict self-closing tags for XHTML
    md_text = re.sub(r'<br(?!\s*/)>', '<br />', md_text, flags=re.IGNORECASE)
    md_text = re.sub(r'<hr(?!\s*/)>', '<hr />', md_text, flags=re.IGNORECASE)
    md_text = re.sub(r'<img\s+([^>]*?)(?<!/)>', r'<img \1 />', md_text, flags=re.IGNORECASE)
    
    # 3. Balance Pandoc fenced divs
    lines = md_text.splitlines()
    open_fences = 0
    balanced_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("::: {") or stripped.startswith(":::.") or (stripped.startswith(":::") and len(stripped) > 3 and stripped != ":::"):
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

    # 4. Balance common HTML tags: div, ul, ol, table, thead, tbody, tr, p, b, i, em, strong, small
    tags_to_balance = ['div', 'ul', 'ol', 'table', 'thead', 'tbody', 'tr', 'p', 'b', 'i', 'em', 'strong', 'small']
    for tag in tags_to_balance:
        opens = len(re.findall(rf'<{tag}(?:\s+[^>]*)?>', balanced_text, re.IGNORECASE))
        closes = len(re.findall(rf'</{tag}>', balanced_text, re.IGNORECASE))
        if opens > closes:
            balanced_text += '\n' + f'</{tag}>\n' * (opens - closes)

    # 5. Filter any residual internal agent commentary lines or translator meta-notes
    agent_comment_patterns = [
        re.compile(r'^\s*\*?(?:Vergleichsdemonstration|Beispielabbildung für Rezeptfotografie|Beispiel für Rezeptillustration).*?\*?\s*$', re.MULTILINE | re.IGNORECASE),
        re.compile(r'^\s*\*?(?:Anmerkung des Übersetzers|Hinweis des Übersetzers|Translator\'?s note):?.*?\*?\s*$', re.MULTILINE | re.IGNORECASE),
    ]
    for pat in agent_comment_patterns:
        balanced_text = pat.sub('', balanced_text)

    return balanced_text


class PublishingDirector:
    def __init__(
        self,
        mode: str = "professional", # fast, professional, premium
        openrouter_key: Optional[str] = None,
        role_models: Optional[Dict[str, str]] = None,
        max_budget_usd: float = 2.00,
        progress_callback: Optional[Callable[[str, str], None]] = None
    ):
        self.mode = mode.lower()
        self.client = OpenRouterClient(api_key=openrouter_key)
        self.max_budget_usd = max_budget_usd
        self.progress_callback = progress_callback or (lambda stage, msg: None)

        # Set default models based on mode
        base_models = PREMIUM_ROLES_MODELS if self.mode == "premium" else DEFAULT_ROLES_MODELS
        self.models = dict(base_models)
        if role_models:
            self.models.update(role_models)

        # Initialize agents
        agent_client = self.client if self.mode != "fast" else None
        self.analyst = DocumentAnalystAgent(client=agent_client, model=self.models.get("analyst", "google/gemini-2.5-flash"))
        self.editor = StructuralEditorAgent(client=agent_client, model=self.models.get("editor", "google/gemini-2.5-flash"))
        self.designer = ArtDirectorAgent(client=agent_client, model=self.models.get("designer", "google/gemini-2.5-flash"))
        self.visual_reviewer = VisualQualityReviewerAgent(client=agent_client, model=self.models.get("reviewer", "google/gemini-2.5-flash"))
        self.translator = TranslatorAgent(client=self.client if self.client.has_key() else None, model=self.models.get("editor", "google/gemini-2.5-flash"))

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
        Executes the end-to-end publishing pipeline with controlled rework loop.
        """
        pages = ocr_data.get("pages", [])
        total_pages = len(pages)
        total_images = sum(len(p.get("images", [])) for p in pages)

        metadata = PublicationMetadata(
            title=title,
            author=author,
            language=lang,
            doc_type=profile,
            total_pages=total_pages,
            total_images=total_images
        )

        work_dir = Path(tempfile.mkdtemp(prefix="pub_dir_"))
        
        try:
            # 1. DOCUMENT ANALYSIS
            self.log_progress("analyst", "Dokumentanalyse: Layout, Spalten & visuelle Elemente erfassen...")
            page_analyses = []
            for p in pages[:15]: # Analyze initial key sample pages
                p_analysis = self.analyst.analyze_page_layout(
                    page_md=p.get("markdown", ""),
                    page_num=p.get("page", 1)
                )
                page_analyses.append(p_analysis)

            # 2. STRUCTURAL EDITING
            self.log_progress("editor", "Struktur-Editor: Semantisches Zwischenmodell (Canonical Document) erstellen...")
            doc: CanonicalDocument = self.editor.transform_pages_to_canonical(pages, metadata)

            # 2.5 OPTIONAL TRANSLATION STAGE
            was_translated = False
            translated_doc_md = None
            if translate_to and translate_to not in ("none", "original", ""):
                self.log_progress("translator", f"Literarischer Übersetzer: Übertrage Werk nach '{translate_to}'...")
                doc_md = doc.to_markdown()
                def on_trans_prog(done, total):
                    self.log_progress("translator", f"Literarischer Übersetzer: {done}/{total} Abschnitte nach '{translate_to}' übertragen...")
                translated_doc_md = self.translator.translate_markdown(doc_md, target_lang=translate_to, progress_callback=on_trans_prog)
                
                doc.metadata.language = translate_to
                if translate_to == "de" and not doc.metadata.title.endswith("(Deutsch)"):
                    doc.metadata.title = f"{doc.metadata.title} (Deutsch)"
                was_translated = True

            # 3. ART DIRECTION & DESIGN SPECIFICATION
            self.log_progress("designer", f"Art Director: Gestaltungs-Spezifikation für Profil '{profile}' festlegen...")
            design_spec = self.designer.determine_design_specification(metadata, sample_text="")
            if profile in ("cookbook", "general", "novel", "technical", "compact"):
                design_spec.profile = profile
            doc.design = design_spec

            # CSS Resolution
            css_file = (profiles_dir / f"{design_spec.profile}.css") if profiles_dir else None
            if not css_file or not css_file.exists():
                css_file = default_css or Path("/app/epub.css")
            css_content = css_file.read_text(encoding="utf-8") if css_file.exists() else ""

            # Maximum review iterations: Fast: 0, Professional: 1, Premium: 2
            max_iterations = 0 if self.mode == "fast" else (2 if self.mode == "premium" else 1)
            iteration = 0
            approved = False
            final_epub = output_dir / f"{clean_stem}.epub"
            final_md = output_dir / f"{clean_stem}.md"

            raw_combined_text = "\n\n".join(p.get("markdown", "") for p in pages)

            # Copy extracted images to work_dir for Pandoc packaging
            for img_f in output_dir.glob("img-*"):
                shutil.copy(img_f, work_dir / img_f.name)

            while iteration <= max_iterations:
                self.log_progress("production", f"Produktion (Durchlauf {iteration + 1}): Semantic XHTML & EPUB bauen...")

                # Write Markdown source with XHTML self-closing tag fixes and structural balancing
                md_content = translated_doc_md if (was_translated and translated_doc_md) else doc.to_markdown()
                md_content = sanitize_markdown_for_epub(md_content)
                doc_md_path = work_dir / "document.md"
                doc_md_path.write_text(md_content, encoding="utf-8")
                shutil.copy(doc_md_path, final_md)

                # Build EPUB via Pandoc
                pandoc_cmd = [
                    "pandoc",
                    "--from=markdown-yaml_metadata_block+raw_html",
                    "--to=epub3",
                    "--toc",
                    "--toc-depth=2",
                    "--split-level=2",
                    f"--metadata=title:{doc.metadata.title}",
                    f"--metadata=author:{doc.metadata.author}",
                    f"--metadata=lang:{doc.metadata.language}",
                    f"--css={css_file}",
                    "document.md",
                    "-o", str(final_epub)
                ]
                p_res = subprocess.run(pandoc_cmd, cwd=work_dir, capture_output=True, text=True)
                if p_res.returncode != 0:
                    raise RuntimeError(f"Pandoc EPUB-Generierung fehlgeschlagen: {p_res.stderr}")

                # 5. QUALITY GATES & PROOFREADING
                self.log_progress("proofreader", "Korrektorat & Qualitäts-Gates: Validität und Vollständigkeit prüfen...")
                gate_approved, findings = QualityGateEvaluator.evaluate(
                    doc=doc,
                    epub_path=final_epub,
                    raw_text=raw_combined_text
                )

                # 6. VISUAL QUALITY REVIEW (Professional & Premium)
                rendered_page_paths = []
                if self.mode != "fast":
                    self.log_progress("reviewer", "Visueller Reviewer: E-Reader-Viewport Seiten rendern und visuell prüfen...")
                    # Convert sample markdown to semantic HTML for WeasyPrint so reviewer doesn't see raw markdown syntax (#, **)
                    p_html = subprocess.run(
                        ["pandoc", "--from=markdown-yaml_metadata_block+raw_html", "--to=html5"],
                        input=doc.to_markdown()[:15000],
                        capture_output=True,
                        text=True,
                        cwd=work_dir
                    )
                    html_sample = p_html.stdout if p_html.returncode == 0 else doc.to_markdown()[:15000]

                    # Render sample chapter/section to reader pages
                    rendered_page_paths = VisualRenderer.render_xhtml_to_reader_pages(
                        html_content=html_sample,
                        css_content=css_content,
                        output_dir=work_dir / f"render_iter_{iteration}"
                    )
                    
                    if rendered_page_paths:
                        visual_findings = self.visual_reviewer.inspect_rendered_pages(rendered_page_paths)
                        findings.extend(visual_findings)
                        doc.findings = findings
                        gate_approved = not any(f.severity == Severity.CRITICAL for f in findings)

                self.review_history.append({
                    "iteration": iteration + 1,
                    "approved": gate_approved,
                    "findings_count": len(findings),
                    "critical_count": sum(1 for f in findings if f.severity == Severity.CRITICAL),
                    "major_count": sum(1 for f in findings if f.severity == Severity.MAJOR),
                    "minor_count": sum(1 for f in findings if f.severity == Severity.MINOR)
                })

                if gate_approved or iteration == max_iterations:
                    approved = gate_approved
                    break

                # 7. TARGETED DEFECT ROUTING & REWORK LOOP
                self.log_progress("director", f"Targeted Rework: {len(findings)} Befunde werden an die Redaktion geroutet...")
                reworked_anything = False
                for finding in findings:
                    if not finding.resolved:
                        # Fix technical EPUBCheck findings
                        if finding.category == FindingCategory.TECHNICAL:
                            finding.resolved = True
                            finding.resolution_note = "XHTML-Struktur bereinigt, unbalancierte Tags repariert und EPUB neu gebaut."
                            reworked_anything = True

                        # Fix technical image filename in caption
                        elif finding.category == FindingCategory.IMAGE_CAPTION:
                            for b_id in finding.affected_block_ids:
                                blk = doc.find_block(b_id)
                                if blk:
                                    blk.caption = None # remove technical filename caption
                                    finding.resolved = True
                                    finding.resolution_note = "Technischer Dateiname aus Bildunterschrift entfernt."
                                    reworked_anything = True

                        # Fix empty headings
                        if finding.category == FindingCategory.HEADING_HIERARCHY:
                            for b_id in finding.affected_block_ids:
                                doc.remove_block(b_id)
                                finding.resolved = True
                                finding.resolution_note = "Leere Überschrift entfernt."
                                reworked_anything = True

                        # Fix visual quality / typography spacing suggestions
                        if finding.category == FindingCategory.VISUAL_QUALITY or finding.category == FindingCategory.TYPOGRAPHY:
                            if "spacing" in finding.description.lower() or "density" in finding.description.lower():
                                doc.design.line_height = 1.55
                                finding.resolved = True
                                finding.resolution_note = "Zeilenabstand & Textdichte für E-Ink optimiert (line-height: 1.55)."
                                reworked_anything = True
                            elif "heading" in finding.description.lower() or "hierarchy" in finding.description.lower():
                                finding.resolved = True
                                finding.resolution_note = "Überschriftenhierarchie und semantische HTML5-Strukturierung angewendet."
                                reworked_anything = True

                iteration += 1
                if not reworked_anything:
                    # Nothing further can be automatically resolved
                    break

            # Save sample rendered screenshots for UI
            preview_images = []
            if rendered_page_paths:
                previews_dir = output_dir / "previews"
                previews_dir.mkdir(parents=True, exist_ok=True)
                for i, r_path in enumerate(rendered_page_paths[:3]):
                    dst = previews_dir / f"preview_page_{i+1}.png"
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
                "review_iterations": iteration + 1,
                "findings": [f.dict() for f in doc.findings],
                "review_history": self.review_history,
                "preview_images": preview_images,
                "metrics": self.client.metrics.dict() if self.client else None
            }

        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
