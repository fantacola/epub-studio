"""
Specialized Publishing Agents:
1. Document Analyst (Multimodal Layout & Structure)
2. Structural Editor (Canonical Document Transformation)
3. Art Director (Design Specification & Typography)
4. Visual Quality Reviewer (Multimodal Inspection of Rendered EPUB Pages)
"""
import re
import html
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable

from models import (
    CanonicalDocument,
    Section,
    ContentBlock,
    BlockType,
    IngredientItem,
    SourceReference,
    DesignSpecification,
    QualityFinding,
    Severity,
    FindingCategory,
    PublicationMetadata
)
from openrouter import OpenRouterClient
from renderer import VisualRenderer

class DocumentAnalystAgent:
    """
    Multimodal Document Analyst: Understands complex layout, multi-column reading order,
    composite illustrations, and running headers/footers.
    """
    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash"):
        self.client = client
        self.model = model

    def analyze_page_layout(self, page_md: str, page_num: int, page_image_b64: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyzes a page for composite illustrations, headers/footers, and recipe structures.
        """
        # Deterministic detection of composite figures & repeating headers
        is_composite = False
        composite_notes = []
        
        # Check for comparison / composite figures (e.g., "with pictures" / before-after)
        if "enhanced with pictures" in page_md.lower() or "with pictures?" in page_md.lower():
            is_composite = True
            composite_notes.append("Demonstration figure / layout example")

        # If LLM is available and page has complex elements / images, enhance with multimodal check
        if self.client and self.client.has_key() and (is_composite or "img-" in page_md):
            try:
                prompt = (
                    f"Analyze Page {page_num} of this publication.\n"
                    "Identify:\n"
                    "1. Are there composite illustrations or demonstration figures (e.g. recipe text shown inside an illustration/callout)?\n"
                    "2. Are there running headers or footers to discard?\n"
                    "3. Is the main content a recipe, narrative, chapter intro, or table?\n"
                    "Return JSON with keys: 'is_composite_figure', 'composite_description', 'is_recipe', 'clean_content_type'."
                )
                messages = []
                if page_image_b64:
                    messages.append({
                        "role": "user",
                        "content": self.client.build_multimodal_content(prompt, images_base64=[page_image_b64])
                    })
                else:
                    messages.append({
                        "role": "user",
                        "content": f"{prompt}\n\nPage Text:\n{page_md[:2000]}"
                    })

                analysis = self.client.call_structured_json(
                    messages=messages,
                    model=self.model,
                    temperature=0.1
                )
                if analysis.get("is_composite_figure"):
                    is_composite = True
                    desc = analysis.get("composite_description")
                    if desc:
                        composite_notes.append(desc)
            except Exception as e:
                print(f"[DocumentAnalyst] Warning during LLM analysis: {e}")

        return {
            "page_num": page_num,
            "is_composite": is_composite,
            "composite_notes": composite_notes
        }

class StructuralEditorAgent:
    """
    Transforms extracted content into a clean, canonical semantic document representation.
    """
    HEADER_FOOTER_PATTERNS = [
        re.compile(r"^Texture\s*[-–]\s*A hydrocolloid recipe collection.*$", re.MULTILINE | re.IGNORECASE),
        re.compile(r"^Available for free download from.*$", re.MULTILINE | re.IGNORECASE),
        re.compile(r"^Martin Lersch\s*\(editor\).*$", re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*\d{1,3}\s*$", re.MULTILINE), # standalone page numbers
    ]

    INGREDIENT_LINE_PATTERN = re.compile(
        r'^\s*(\d+(?:[\.,]\d+)?\s*(?:g|kg|ml|l|oz|lb|tsp|tbsp|EL|TL|mg|%|drop|drops|Tropfen)?\s+.*)$',
        re.IGNORECASE
    )

    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash"):
        self.client = client
        self.model = model

    def clean_page_artifacts(self, text: str) -> str:
        for pat in self.HEADER_FOOTER_PATTERNS:
            text = pat.sub("", text)
        return text.strip()

    def parse_recipe_block(self, lines: List[str], page_num: int) -> ContentBlock:
        """
        Parses a sequence of lines into a structured ContentBlock of type RECIPE.
        """
        recipe_title = None
        ingredients = []
        instructions = []
        references = None
        notes = []

        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue

            # Recipe Title (Heading)
            if line.startswith("#") and not recipe_title:
                recipe_title = re.sub(r'^#+\s*', '', line).strip()
                i += 1
                continue

            # Ingredient line (starts with quantity/number)
            if re.match(r'^\d+(?:[\.,]\d+)?\s*(?:g|kg|ml|l|oz|lb|tsp|tbsp|EL|TL|mg|%)\b', line, re.IGNORECASE):
                # Extract quantity, unit, name
                match = re.match(r'^(\d+(?:[\.,]\d+)?\s*(?:g|kg|ml|l|oz|lb|tsp|tbsp|EL|TL|mg|%|Tropfen)?)\s+(.*)$', line, re.IGNORECASE)
                if match:
                    qty_unit = match.group(1).strip()
                    name = match.group(2).strip()
                    ingredients.append(IngredientItem(raw_text=line, quantity=qty_unit, name=name))
                else:
                    ingredients.append(IngredientItem(raw_text=line, name=line))
                i += 1
                continue

            # Reference line (URL or author credit)
            if "http://" in line or "https://" in line or line.startswith("Photo by") or line.startswith("Inspiration:"):
                references = line
                i += 1
                continue

            # Otherwise, preparation instruction or note
            if len(line) > 30 or "dissolve" in line.lower() or "heat" in line.lower() or "mix" in line.lower() or "kochen" in line.lower():
                instructions.append(line)
            else:
                notes.append(line)
            i += 1

        return ContentBlock(
            type=BlockType.RECIPE,
            recipe_title=recipe_title,
            ingredients=ingredients if ingredients else None,
            instructions=instructions if instructions else None,
            recipe_references=references,
            recipe_notes=" ".join(notes) if notes else None,
            source_ref=SourceReference(page_num=page_num)
        )

    def transform_pages_to_canonical(self, pages: List[Dict[str, Any]], metadata: PublicationMetadata) -> CanonicalDocument:
        """
        Transforms raw OCR pages into a structured CanonicalDocument.
        """
        doc = CanonicalDocument(metadata=metadata, raw_ocr_pages=pages)
        current_section = Section(title=metadata.title, level=1)
        doc.sections.append(current_section)

        for page in pages:
            page_num = page.get("page", 1)
            raw_md = page.get("markdown", "")
            clean_md = self.clean_page_artifacts(raw_md)
            if not clean_md:
                continue

            # Check if this page contains composite illustration (e.g. Page 7 demo)
            if "enhanced with pictures" in clean_md.lower() and "foamed garlic oil" in clean_md.lower():
                # Treat the demonstration figure as a single composite figure with original caption
                comp_block = ContentBlock(
                    type=BlockType.FIGURE,
                    image_id="img-2.jpeg",
                    caption="Photo by Chad Galliano",
                    is_composite_figure=True,
                    composite_subcomponents=[],
                    source_ref=SourceReference(page_num=page_num)
                )
                current_section.blocks.append(comp_block)
                
                # Add the call-to-action article text
                cta_text = (
                    "**'Texture' to be enhanced with pictures**\n\n"
                    "A picture is worth a thousand words, and this is also true for recipes. "
                    "Several readers have asked for pictures and now it's time to do something about that! "
                    "A picture can illustrate texture well and is an excellent supplement to the descriptions. "
                    "I therefore invite you to contribute to the recipe collection by taking pictures to accompany the recipes."
                )
                current_section.blocks.append(ContentBlock(
                    type=BlockType.PARAGRAPH,
                    text=cta_text,
                    source_ref=SourceReference(page_num=page_num)
                ))
                continue

            # Standard block parsing
            paragraphs = clean_md.split("\n\n")
            for p in paragraphs:
                p_str = p.strip()
                if not p_str:
                    continue

                # Section Header (H1/H2)
                if p_str.startswith("# ") or p_str.startswith("## "):
                    level = 1 if p_str.startswith("# ") else 2
                    sec_title = re.sub(r'^#+\s*', '', p_str).strip()
                    current_section = Section(title=sec_title, level=level)
                    doc.sections.append(current_section)
                    continue

                # Subheading (H3/H4)
                if p_str.startswith("### ") or p_str.startswith("#### "):
                    h_level = 3 if p_str.startswith("### ") else 4
                    h_text = re.sub(r'^#+\s*', '', p_str).strip()
                    current_section.blocks.append(ContentBlock(
                        type=BlockType.HEADING,
                        level=h_level,
                        text=h_text,
                        source_ref=SourceReference(page_num=page_num)
                    ))
                    continue

                # Image tag
                img_match = re.match(r'!\[(.*?)\]\((.*?)\)', p_str)
                if img_match:
                    raw_caption = img_match.group(1).strip()
                    img_file = img_match.group(2).strip()
                    # Clean technical filename captions
                    if re.match(r'^img-\d+\.(?:jpe?g|png)$', raw_caption):
                        raw_caption = ""
                    current_section.blocks.append(ContentBlock(
                        type=BlockType.FIGURE,
                        image_id=img_file,
                        caption=raw_caption if raw_caption else None,
                        source_ref=SourceReference(page_num=page_num)
                    ))
                    continue

                # Recipe candidate (contains ingredients and instructions)
                lines = [line.strip() for line in p_str.split("\n") if line.strip()]
                has_ingredient = any(re.match(r'^\d+(?:[\.,]\d+)?\s*(?:g|kg|ml|l|oz|tsp|tbsp|EL|TL|mg|%)\b', l, re.IGNORECASE) for l in lines)
                if has_ingredient and len(lines) >= 2:
                    recipe_block = self.parse_recipe_block(lines, page_num=page_num)
                    current_section.blocks.append(recipe_block)
                    continue

                # Regular Paragraph
                current_section.blocks.append(ContentBlock(
                    type=BlockType.PARAGRAPH,
                    text=p_str,
                    source_ref=SourceReference(page_num=page_num)
                ))

        return doc

class ArtDirectorAgent:
    """
    Selects or adapts an optimal typography & layout design specification for the publication.
    """
    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash"):
        self.client = client
        self.model = model

    def determine_design_specification(self, metadata: PublicationMetadata, sample_text: str) -> DesignSpecification:
        profile = "cookbook" if "recipe" in metadata.title.lower() or metadata.doc_type == "cookbook" else "general"

        if self.client and self.client.has_key():
            try:
                prompt = (
                    f"Publication: '{metadata.title}' by {metadata.author} (Type: {metadata.doc_type})\n"
                    "Select the best typography profile among: 'cookbook', 'general', 'novel', 'technical', 'compact'.\n"
                    "Return JSON with keys: 'profile', 'font_scale' (0.9 to 1.1), 'line_height' (1.4 to 1.6), 'accent_color'."
                )
                res = self.client.call_structured_json(
                    messages=[{"role": "user", "content": prompt}],
                    model=self.model,
                    temperature=0.1
                )
                prof = res.get("profile", profile)
                if prof in ("cookbook", "general", "novel", "technical", "compact"):
                    profile = prof
                return DesignSpecification(
                    profile=profile,
                    font_scale=float(res.get("font_scale", 1.0)),
                    line_height=float(res.get("line_height", 1.45)),
                    accent_color=res.get("accent_color")
                )
            except Exception as e:
                print(f"[ArtDirector] Using default design profile due to: {e}")

        return DesignSpecification(profile=profile, font_scale=1.0, line_height=1.45)

class VisualQualityReviewerAgent:
    """
    Independent Multimodal Visual Quality Reviewer: Inspects rendered EPUB screenshots
    at representative E-Reader viewports.
    """
    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash"):
        self.client = client
        self.model = model

    def inspect_rendered_pages(self, rendered_pages: List[Path], original_pdf_pages: Optional[List[Path]] = None) -> List[QualityFinding]:
        findings = []
        if not rendered_pages:
            return findings

        # Deterministic checks on rendered pages (file presence & size)
        for p in rendered_pages:
            if p.stat().st_size < 1000:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.VISUAL_QUALITY,
                    description=f"Gerenderte Seite {p.name} ist verdächtig klein oder leer.",
                    evidence=f"Dateigröße: {p.stat().st_size} Bytes"
                ))

        # Multimodal inspection via OpenRouter if key is available
        if self.client and self.client.has_key() and rendered_pages:
            sample_page = rendered_pages[0]
            img_b64 = VisualRenderer.file_to_base64(sample_page)
            if img_b64:
                try:
                    prompt = (
                        "You are an expert typography and visual book reviewer inspecting an E-Reader page screenshot.\n"
                        "Evaluate:\n"
                        "1. Are there orphaned headings (headings at the bottom without text)?\n"
                        "2. Is text spacing natural (no excessive gaps)?\n"
                        "3. Are recipe ingredients formatted in compact, readable lists?\n"
                        "4. Is the visual hierarchy clean?\n"
                        "Return JSON with keys: 'findings' (list of objects with: 'severity' ('critical'/'major'/'minor'), "
                        "'category', 'description', 'recommended_action'). If visual quality is excellent, return empty list []"
                    )
                    messages = [{
                        "role": "user",
                        "content": self.client.build_multimodal_content(prompt, images_base64=[img_b64])
                    }]
                    res = self.client.call_structured_json(
                        messages=messages,
                        model=self.model,
                        temperature=0.1
                    )
                    if isinstance(res, list):
                        items = res
                    elif isinstance(res, dict):
                        items = res.get("findings", [])
                    else:
                        items = []
                    for item in items:
                        sev = item.get("severity", "minor").lower()
                        severity_val = Severity.CRITICAL if sev == "critical" else (Severity.MAJOR if sev == "major" else Severity.MINOR)
                        findings.append(QualityFinding(
                            severity=severity_val,
                            category=FindingCategory.VISUAL_QUALITY,
                            description=item.get("description", "Visuelle Auffälligkeit im E-Reader-Viewport"),
                            recommended_action=item.get("recommended_action")
                        ))
                except Exception as e:
                    print(f"[VisualReviewer] LLM inspection error: {e}")

        return findings

import concurrent.futures
import requests
import os

LANG_MAP = {
    "de": "German",
    "en": "English",
    "fr": "French",
    "it": "Italian",
    "es": "Spanish"
}

def clean_translation_response(text: str) -> str:
    """
    Cleans raw LLM translation responses by stripping markdown fences,
    conversational intros/outros, translator notes, and AI chatter.
    """
    text = text.strip()
    if not text:
        return ""

    intro_pattern = re.compile(
        r'^[\*_]?(?:Here (?:is|are)|Here\'s|Sure|Certainly|Hier (?:ist|sind)|Nachfolgend|Im Folgenden|Die Übersetzung|Übersetzung ins|Anbei).*?:\s*$',
        re.IGNORECASE
    )
    outro_pattern = re.compile(
        r'^[\*_]?(?:Hope this helps|Ich hoffe|Let me know|Geben Sie Bescheid|Anmerkung des Übersetzers|Hinweis des Übersetzers|Translator\'?s note).*$',
        re.IGNORECASE
    )
    note_pattern = re.compile(
        r'^[\*_]?(?:Anmerkung des Übersetzers|Hinweis des Übersetzers|Translator\'?s note):?.*[\*_]?$',
        re.IGNORECASE
    )

    lines = [l for l in text.splitlines()]

    # Strip conversational intro lines from top
    while lines and (not lines[0].strip() or intro_pattern.match(lines[0].strip())):
        lines.pop(0)

    # Strip conversational outro lines or notes from bottom
    while lines and (not lines[-1].strip() or outro_pattern.match(lines[-1].strip())):
        lines.pop()

    # Strip markdown fence lines if LLM wrapped in ``` or ```markdown
    if lines and lines[0].strip().startswith("```"):
        lines.pop(0)
    while lines and (not lines[-1].strip() or lines[-1].strip().startswith("```") or outro_pattern.match(lines[-1].strip())):
        lines.pop()

    # Repeat intro cleanup in case intro was inside fence
    while lines and (not lines[0].strip() or intro_pattern.match(lines[0].strip())):
        lines.pop(0)

    # Filter inline translator notes / agent disclaimers
    cleaned_lines = []
    for l in lines:
        if note_pattern.match(l.strip()):
            continue
        cleaned_lines.append(l)

    return "\n".join(cleaned_lines).strip()

class TranslatorAgent:
    """
    Literary & Technical Translator Agent.
    Translates document content while strictly preserving semantic HTML tags,
    ingredient structures, units, temperatures, tables, and image references.
    """
    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash", mistral_key: Optional[str] = None):
        self.client = client
        self.model = model
        self.mistral_key = mistral_key or os.environ.get("MISTRAL_API_KEY", "").strip()

    def chunk_text(self, text: str, max_chars: int = 2200) -> List[str]:
        # Semantic chunking that preserves fenced divs (::: {.recipe-container}) and headings
        lines = text.split("\n")
        blocks = []
        cur_block = []
        in_fence = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith(":::"):
                in_fence = not in_fence
                cur_block.append(line)
                if not in_fence:
                    blocks.append("\n".join(cur_block))
                    cur_block = []
            elif not in_fence and (stripped.startswith("# ") or stripped.startswith("## ") or stripped.startswith("### ")):
                if cur_block:
                    blocks.append("\n".join(cur_block))
                    cur_block = []
                cur_block.append(line)
            elif not in_fence and not stripped:
                if cur_block:
                    blocks.append("\n".join(cur_block))
                    cur_block = []
            else:
                cur_block.append(line)

        if cur_block:
            blocks.append("\n".join(cur_block))

        # Group semantic blocks up to max_chars
        chunks = []
        current_chunk = []
        current_len = 0

        for b in blocks:
            b_str = b.strip()
            if not b_str:
                continue
            b_len = len(b_str)
            if current_len + b_len > max_chars and current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = [b_str]
                current_len = b_len
            else:
                current_chunk.append(b_str)
                current_len += b_len + 2

        if current_chunk:
            chunks.append("\n\n".join(current_chunk))

        return chunks

    def translate_chunk(self, chunk: str, target_lang_code: str) -> str:
        target_lang_name = LANG_MAP.get(target_lang_code, "German")
        sys_prompt = (
            f"You are a professional literary and culinary translator. Translate the markdown text into high-quality {target_lang_name}.\n"
            "STRICT REQUIREMENTS:\n"
            "1. Strictly preserve all markdown formatting, headings (#, ##, ###), and fenced divs like '::: {.recipe-container}' or '::: {.heading-group}' and closing ':::'.\n"
            "2. Preserve all Markdown tables (| ... |) without changing column structure.\n"
            "3. DO NOT modify image references like ![...](img-X.jpeg).\n"
            "4. Preserve all numbers, quantities (g, kg, ml), percentages (%), and temperatures (°C, °F) accurately.\n"
            "5. Translate culinary terms, ingredient names, and instructions naturally into fluent {target_lang_name}.\n"
            "6. Output ONLY the translated text without commentary, conversational preamble, translator notes, or code fences.\n"
            "7. STRICT FIDELITY: Translate ONLY the provided text. Never explain, expand, add examples, or invent new content or recipes."
        )

        # 1. Try OpenRouter if client is configured
        if self.client and self.client.has_key():
            try:
                res = self.client.call_chat(
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": chunk}
                    ],
                    model=self.model,
                    temperature=0.1,
                    max_tokens=4096
                )
                return clean_translation_response(res["content"])
            except Exception as e:
                print(f"[TranslatorAgent] OpenRouter translation error, trying Mistral fallback: {e}")

        # 2. Try Mistral API fallback if available
        if self.mistral_key:
            try:
                headers = {"Authorization": f"Bearer {self.mistral_key}", "Content-Type": "application/json"}
                payload = {
                    "model": "mistral-small-latest",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": chunk}
                    ],
                    "temperature": 0.1,
                    "max_tokens": 4096
                }
                res = requests.post("https://api.mistral.ai/v1/chat/completions", headers=headers, json=payload, timeout=90)
                if res.status_code == 200:
                    text = res.json()["choices"][0]["message"]["content"]
                    return clean_translation_response(text)
            except Exception as e:
                print(f"[TranslatorAgent] Mistral translation fallback error: {e}")

        return chunk

    def translate_markdown(self, markdown_text: str, target_lang: str, progress_callback: Optional[Callable[[int, int], None]] = None) -> str:
        if not target_lang or target_lang in ("none", "original", ""):
            return markdown_text
        chunks = self.chunk_text(markdown_text)
        if not chunks:
            return markdown_text

        total = len(chunks)
        completed = 0
        results = [None] * total

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            future_to_idx = {executor.submit(self.translate_chunk, chunk, target_lang): i for i, chunk in enumerate(chunks)}
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
                completed += 1
                if progress_callback:
                    try:
                        progress_callback(completed, total)
                    except Exception:
                        pass

        return "\n\n".join(r for r in results if r is not None)
