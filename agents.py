"""
Specialized Publishing Agents:
1. Document Analyst (Heading Outline & Structure Normalization)
2. Structural Editor (Canonical Document Transformation & Lossless Recipe Parsing)
3. Art Director (Design Specification & Typography)
4. Visual Quality Reviewer (Multimodal Inspection of Rendered EPUB Pages)
5. Literary & Technical Translator (Glossary-Aware Chunk Translation with Verification)
"""
import concurrent.futures
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from models import (
    BlockType,
    CanonicalDocument,
    ContentBlock,
    DesignSpecification,
    FindingCategory,
    IngredientItem,
    PublicationMetadata,
    QualityFinding,
    Section,
    Severity,
    SourceReference,
)
from openrouter import BudgetExceededError, OpenRouterClient
from processor import preprocess_pages
from renderer import VisualRenderer

TECH_FILENAME_RE = re.compile(r'^img-\d+\.(?:jpe?g|png|webp)$', re.IGNORECASE)


class DocumentAnalystAgent:
    """
    Document Analyst: Normalizes the document's heading hierarchy using deterministic
    outline alignment and an optional single LLM pass over the compact heading list.
    """
    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash"):
        self.client = client
        self.model = model

    @staticmethod
    def _clean_heading_text(text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("**") and cleaned.endswith("**") and len(cleaned) > 4:
            cleaned = cleaned[2:-2].strip()
        elif cleaned.startswith("__") and cleaned.endswith("__") and len(cleaned) > 4:
            cleaned = cleaned[2:-2].strip()
        return re.sub(r'\s+', ' ', cleaned)

    def normalize_heading_outline(
        self,
        doc: CanonicalDocument,
        pdf_outline: Optional[List[Tuple[int, str]]] = None
    ) -> Dict[str, Any]:
        outline_map: Dict[str, int] = {}
        if pdf_outline:
            for lvl, title in pdf_outline:
                key = self._clean_heading_text(title).lower()
                if key and key not in outline_map:
                    outline_map[key] = max(1, min(lvl, 4))

        # 1. Deterministic pass: clean bold wrappers, align with PDF outline, compress levels
        for s_idx, sec in enumerate(doc.sections):
            sec.title = self._clean_heading_text(sec.title)
            if sec.title.lower() in outline_map and s_idx > 0:
                sec.level = outline_map[sec.title.lower()]
            sec.level = max(1, min(sec.level, 4))

            for b in sec.blocks:
                if b.type == BlockType.HEADING and b.text:
                    b.text = self._clean_heading_text(b.text)
                    b.level = max(1, min(b.level or 3, 4))

        # Compress skipped heading levels
        last_level = 1
        for s_idx, sec in enumerate(doc.sections):
            if s_idx > 0 and sec.level > last_level + 1:
                sec.level = last_level + 1
            last_level = sec.level
            sec_last = sec.level
            for b in sec.blocks:
                if b.type == BlockType.HEADING:
                    lvl = b.level or (sec_last + 1)
                    if lvl > sec_last + 1:
                        lvl = sec_last + 1
                    b.level = max(2, min(lvl, 4))
                    sec_last = b.level

        headings_summary: List[Dict[str, Any]] = []
        refs: List[Tuple[str, int, int]] = []
        for s_idx, sec in enumerate(doc.sections):
            if s_idx > 0:  # Never demote the root document section
                headings_summary.append({"idx": len(headings_summary), "level": sec.level, "text": sec.title[:140]})
                refs.append(("section", s_idx, -1))
            for b_idx, b in enumerate(sec.blocks):
                if b.type == BlockType.HEADING and b.text:
                    headings_summary.append({"idx": len(headings_summary), "level": b.level or 3, "text": b.text[:140]})
                    refs.append(("block", s_idx, b_idx))

        demoted = 0
        adjusted = 0

        # 2. Optional single LLM pass over the compact heading list (up to 120 items)
        if self.client and self.client.has_key() and headings_summary:
            try:
                sample = headings_summary[:120]
                prompt = (
                    f"Publication: '{doc.metadata.title}' (Type: {doc.metadata.doc_type}).\n"
                    "Review these extracted headings. Identify any false-positive headings (e.g. normal sentences, "
                    "page artifacts, or body fragments) to demote to regular paragraphs, and normalize genuine heading levels (1..4).\n"
                    "Return JSON: {\"headings\": [{\"idx\": int, \"keep_as_heading\": bool, \"level\": int}]}.\n\n"
                    f"Headings:\n{sample}"
                )
                res = self.client.call_structured_json(
                    messages=[{"role": "user", "content": prompt}],
                    model=self.model,
                    temperature=0.1
                )
                decisions = {
                    item["idx"]: item
                    for item in (res.get("headings") or [])
                    if isinstance(item, dict) and "idx" in item
                }
                # Apply updates to blocks and sections safely (demote sections by merging into predecessor)
                sections_to_merge = set()
                for idx, (kind, s_idx, b_idx) in enumerate(refs):
                    dec = decisions.get(idx)
                    if not dec:
                        continue
                    keep = dec.get("keep_as_heading", True)
                    new_lvl = max(1, min(int(dec.get("level", 2)), 4))
                    if kind == "block":
                        blk = doc.sections[s_idx].blocks[b_idx]
                        if not keep:
                            blk.type = BlockType.PARAGRAPH
                            blk.level = None
                            demoted += 1
                        elif blk.level != new_lvl:
                            blk.level = max(2, new_lvl)
                            adjusted += 1
                    elif kind == "section":
                        if not keep:
                            sections_to_merge.add(s_idx)
                        elif doc.sections[s_idx].level != new_lvl:
                            doc.sections[s_idx].level = new_lvl
                            adjusted += 1

                if sections_to_merge:
                    new_sections: List[Section] = []
                    for s_idx, sec in enumerate(doc.sections):
                        if s_idx in sections_to_merge and new_sections:
                            prev_sec = new_sections[-1]
                            if sec.title.strip():
                                prev_sec.blocks.append(ContentBlock(
                                    type=BlockType.PARAGRAPH,
                                    text=sec.title,
                                    source_ref=sec.blocks[0].source_ref if sec.blocks else None
                                ))
                            prev_sec.blocks.extend(sec.blocks)
                            demoted += 1
                        else:
                            new_sections.append(sec)
                    doc.sections = new_sections

            except BudgetExceededError as e:
                print(f"[DocumentAnalyst] Budget cap reached during outline normalization: {e}")
            except Exception as e:
                print(f"[DocumentAnalyst] Warning during outline normalization: {e}")

        return {
            "total_headings": len(headings_summary),
            "pdf_outline_entries": len(pdf_outline or []),
            "demoted": demoted,
            "adjusted": adjusted
        }


class StructuralEditorAgent:
    """
    Transforms preprocessed pages into a clean, canonical semantic document representation
    with lossless, sequence-preserving recipe parsing.
    """
    UNIT_INGREDIENT_RE = re.compile(
        r'^\s*(?:'
        r'\d+(?:[.,/]\d+)?(?:\s*[-–]\s*\d+(?:[.,/]\d+)?)?\s*'
        r'(?:g|kg|mg|ml|cl|dl|l|liter|oz|lb|lbs|tsp|tbsp|cup|cups|el|tl|prise|prisen|'
        r'bund|zehe|zehen|stück|stk|scheibe|scheiben|dose|dosen|pck|pkg|packung|'
        r'tropfen|drop|drops|pinch|dash|%|ppm)\b'
        r'|[¼½¾⅓⅔]\s*(?:g|kg|mg|ml|cl|dl|l|oz|lb|tsp|tbsp|cup|cups|el|tl|prise|bund|zehe|stück|dose|packung)?\b'
        r')',
        re.IGNORECASE,
    )
    COUNTED_INGREDIENT_RE = re.compile(
        r'^\s*(?:\d+(?:[.,/]\d+)?(?:\s*[-–]\s*\d+(?:[.,/]\d+)?)?|[¼½¾⅓⅔])\s+[A-Za-zÄÖÜäöüß]',
    )
    NUMBERED_STEP_RE = re.compile(r'^\s*\d{1,2}[\.\)]\s+')
    COOKING_VERB_RE = re.compile(
        r'\b(?:verrühren|ruhen|mischen|kochen|backen|erhitzen|schneiden|servieren|geben|ziehen|'
        r'abkühlen|aufkochen|unterheben|abschmecken|braten|dünsten|pürieren|schlagen|sieben|'
        r'mix|heat|bake|stir|cook|boil|add|dissolve|serve|whisk|pour|blend|chill|strain|'
        r'allow|bring|simmer|melt|cool|refrigerate|freeze|shake|foam|combine|fold)\b',
        re.IGNORECASE,
    )
    EXPLICIT_NOTE_RE = re.compile(r'^\s*\*?(?:note|hinweis|tipp|tip)\s*:', re.IGNORECASE)
    LIST_ITEM_RE = re.compile(r'^(?:[-*•]\s+|\d+[\.\)]\s+)(.+)$')

    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash"):
        self.client = client
        self.model = model

    @classmethod
    def is_strong_ingredient(cls, line: str) -> bool:
        stripped = line.strip()
        if not stripped or cls.NUMBERED_STEP_RE.match(stripped):
            return False
        if cls.UNIT_INGREDIENT_RE.match(stripped):
            return True
        if (
            len(stripped) <= 70
            and not stripped.endswith((".", "!", "?", ":"))
            and cls.COUNTED_INGREDIENT_RE.match(stripped)
            and not cls.COOKING_VERB_RE.search(stripped)
        ):
            return True
        return False

    @classmethod
    def _is_reference_line(cls, line: str) -> bool:
        stripped = line.strip()
        return (
            "http://" in stripped
            or "https://" in stripped
            or stripped.startswith(("Photo by", "Inspiration:", "Quelle:", "Source:"))
        )

    @classmethod
    def _is_explicit_note(cls, line: str) -> bool:
        return bool(cls.EXPLICIT_NOTE_RE.match(line.strip()))

    @classmethod
    def _is_unitless_ingredient(cls, line: str) -> bool:
        stripped = line.strip()
        if not stripped or len(stripped) > 45:
            return False
        if len(stripped.split()) > 5:
            return False
        if stripped.endswith((".", "!", "?", ":")):
            return False
        if cls._is_reference_line(stripped) or cls._is_explicit_note(stripped):
            return False
        if cls.COOKING_VERB_RE.search(stripped):
            return False
        return True

    @classmethod
    def _parse_ingredient_item(cls, line: str) -> IngredientItem:
        match = re.match(
            r'^(\d+(?:[.,/]\d+)?(?:\s*[-–]\s*\d+(?:[.,/]\d+)?)?\s*'
            r'(?:g|kg|mg|ml|cl|dl|l|liter|oz|lb|lbs|tsp|tbsp|cup|cups|el|tl|prise|prisen|'
            r'bund|zehe|zehen|stück|stk|scheibe|scheiben|dose|dosen|pck|pkg|packung|'
            r'tropfen|drop|drops|pinch|dash|%|ppm)?)\s+(.*)$',
            line.strip(),
            re.IGNORECASE,
        )
        if match:
            return IngredientItem(
                raw_text=line.strip(),
                quantity=match.group(1).strip(),
                name=match.group(2).strip(),
            )
        return IngredientItem(raw_text=line.strip(), name=line.strip())

    def parse_recipe_block(
        self,
        lines: List[str],
        page_num: int,
        initial_title: Optional[str] = None
    ) -> ContentBlock:
        """
        Losslessly parses a sequence of lines into a structured RECIPE ContentBlock.
        Preserves exact chronological order via recipe_elements without dropping or
        reclassifying short preparation steps into notes.
        """
        recipe_title = initial_title
        ingredients: List[IngredientItem] = []
        instructions: List[str] = []
        notes: List[str] = []
        references: List[str] = []
        recipe_elements: List[Dict[str, Any]] = []

        in_ingredients = False

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("#") and not recipe_title:
                recipe_title = re.sub(r'^#+\s*', '', line).strip()
                continue

            is_ing = self.is_strong_ingredient(line) or (in_ingredients and self._is_unitless_ingredient(line))
            if is_ing:
                in_ingredients = True
                ingredients.append(self._parse_ingredient_item(line))
                if recipe_elements and recipe_elements[-1]["kind"] == "ingredients":
                    recipe_elements[-1]["items"].append(line)
                else:
                    recipe_elements.append({"kind": "ingredients", "items": [line]})
                continue

            in_ingredients = False

            if self._is_reference_line(line):
                references.append(line)
                recipe_elements.append({"kind": "reference", "text": line})
                continue

            if self._is_explicit_note(line):
                notes.append(line)
                recipe_elements.append({"kind": "note", "text": line})
                continue

            instructions.append(line)
            recipe_elements.append({"kind": "instruction", "text": line})

        return ContentBlock(
            type=BlockType.RECIPE,
            recipe_title=recipe_title,
            ingredients=ingredients if ingredients else None,
            instructions=instructions if instructions else None,
            recipe_references=" ".join(references) if references else None,
            recipe_notes=" ".join(notes) if notes else None,
            recipe_elements=recipe_elements if recipe_elements else None,
            source_ref=SourceReference(page_num=page_num),
        )

    @staticmethod
    def _is_pipe_table(lines: List[str]) -> bool:
        if len(lines) < 2:
            return False
        if not all(l.startswith("|") for l in lines):
            return False
        sep = lines[1].replace(" ", "")
        return bool(re.match(r'^\|(?::?-+:?\|)+$', sep))

    @staticmethod
    def _parse_pipe_table(lines: List[str], page_num: int) -> ContentBlock:
        def _split_row(row_line: str) -> List[str]:
            inner = row_line.strip()
            if inner.startswith("|"):
                inner = inner[1:]
            if inner.endswith("|"):
                inner = inner[:-1]
            # Split on unescaped pipes
            cells = re.split(r'(?<!\\)\|', inner)
            return [c.replace(r'\|', '|').strip() for c in cells]

        headers = _split_row(lines[0])
        rows = [_split_row(l) for l in lines[2:] if l.strip()]
        return ContentBlock(
            type=BlockType.TABLE,
            table_headers=headers,
            table_rows=rows,
            source_ref=SourceReference(page_num=page_num),
        )

    def _is_recipe_para(self, lines: List[str], doc_type: str) -> bool:
        if doc_type == "novel":
            return False
        strong_count = sum(1 for l in lines if self.is_strong_ingredient(l))
        if doc_type in ("cookbook", "compact"):
            return strong_count >= 1
        return strong_count >= 2

    def transform_pages_to_canonical(
        self,
        pages: List[Dict[str, Any]],
        metadata: PublicationMetadata,
        already_preprocessed: bool = False,
    ) -> CanonicalDocument:
        """
        Transforms OCR pages into a structured CanonicalDocument without
        book-specific hardcoding or content loss.
        """
        if not already_preprocessed:
            pages, _ = preprocess_pages(pages)

        doc = CanonicalDocument(metadata=metadata, raw_ocr_pages=pages)
        current_section = Section(title=metadata.title, level=1)
        doc.sections.append(current_section)

        # Flatten paragraphs across pages so multi-paragraph recipes stay unified
        flat_paras: List[Tuple[int, str]] = []
        for page in pages:
            page_num = page.get("page", page.get("index", 1))
            raw_md = (page.get("markdown") or "").strip()
            if not raw_md:
                continue
            for p in raw_md.split("\n\n"):
                p_str = p.strip()
                if p_str:
                    flat_paras.append((page_num, p_str))

        i = 0
        n = len(flat_paras)
        while i < n:
            page_num, p_str = flat_paras[i]

            # Section Header (H1/H2)
            if p_str.startswith("# ") or p_str.startswith("## "):
                level = 1 if p_str.startswith("# ") else 2
                sec_title = re.sub(r'^#+\s*', '', p_str).strip()
                if sec_title:
                    current_section = Section(title=sec_title, level=level)
                    doc.sections.append(current_section)
                i += 1
                continue

            # Standalone Image tag
            img_match = re.match(r'^!\[(.*?)\]\((.*?)\)$', p_str)
            if img_match:
                raw_caption = img_match.group(1).strip()
                img_file = img_match.group(2).strip()
                if TECH_FILENAME_RE.match(raw_caption):
                    raw_caption = ""
                ctx_title = current_section.title.strip() if current_section and current_section.title else ""
                contextual_alt = (
                    f"Abbildung: {ctx_title}"
                    if (ctx_title and ctx_title.lower() != "unbekannt")
                    else "Illustration"
                )
                current_section.blocks.append(ContentBlock(
                    type=BlockType.FIGURE,
                    image_id=img_file,
                    caption=raw_caption if raw_caption else None,
                    alt_text=raw_caption if raw_caption else contextual_alt,
                    source_ref=SourceReference(page_num=page_num),
                ))
                i += 1
                continue

            lines = [line.strip() for line in p_str.split("\n") if line.strip()]

            # Pipe Table
            if self._is_pipe_table(lines):
                current_section.blocks.append(self._parse_pipe_table(lines, page_num=page_num))
                i += 1
                continue

            # Recipe starting with ### / #### heading followed by ingredient paragraph
            if (p_str.startswith("### ") or p_str.startswith("#### ")) and metadata.doc_type != "novel":
                h_text = re.sub(r'^#+\s*', '', p_str).strip()
                if i + 1 < n:
                    next_lines = [l.strip() for l in flat_paras[i + 1][1].split("\n") if l.strip()]
                    if next_lines and self.is_strong_ingredient(next_lines[0]):
                        recipe_lines, consumed = self._collect_recipe_paragraphs(
                            flat_paras, i + 1, metadata.doc_type
                        )
                        current_section.blocks.append(
                            self.parse_recipe_block(recipe_lines, page_num=page_num, initial_title=h_text)
                        )
                        i += 1 + consumed
                        continue

                # Regular Subheading (H3/H4)
                h_level = 3 if p_str.startswith("### ") else 4
                current_section.blocks.append(ContentBlock(
                    type=BlockType.HEADING,
                    level=h_level,
                    text=h_text,
                    source_ref=SourceReference(page_num=page_num),
                ))
                i += 1
                continue

            # Recipe starting directly with ingredients (single- or multi-paragraph)
            if self._is_recipe_para(lines, metadata.doc_type):
                recipe_lines, consumed = self._collect_recipe_paragraphs(
                    flat_paras, i, metadata.doc_type
                )
                current_section.blocks.append(self.parse_recipe_block(recipe_lines, page_num=page_num))
                i += consumed
                continue

            # Markdown list block
            if len(lines) >= 1 and all(self.LIST_ITEM_RE.match(l) for l in lines):
                is_ordered = all(re.match(r'^\d+[\.\)]\s+', l) for l in lines)
                items = [self.LIST_ITEM_RE.match(l).group(1).strip() for l in lines]
                current_section.blocks.append(ContentBlock(
                    type=BlockType.LIST,
                    items=items,
                    is_ordered=is_ordered,
                    source_ref=SourceReference(page_num=page_num),
                ))
                i += 1
                continue

            # Regular Paragraph
            current_section.blocks.append(ContentBlock(
                type=BlockType.PARAGRAPH,
                text=p_str,
                source_ref=SourceReference(page_num=page_num),
            ))
            i += 1

        return doc

    def _collect_recipe_paragraphs(
        self,
        flat_paras: List[Tuple[int, str]],
        start_idx: int,
        doc_type: str,
    ) -> Tuple[List[str], int]:
        """
        Collects consecutive paragraphs belonging to one recipe (ingredients,
        instructions, notes, reference) without crossing into headings, tables,
        images, or a new recipe's ingredients.
        """
        collected: List[str] = []
        idx = start_idx
        n = len(flat_paras)
        saw_instructions = False

        while idx < n:
            _, p_str = flat_paras[idx]
            lines = [l.strip() for l in p_str.split("\n") if l.strip()]
            if not lines:
                idx += 1
                continue

            # Stop on structural boundaries
            if idx > start_idx:
                if p_str.startswith("#") or re.match(r'^!\[.*?\]\(.*?\)$', p_str) or self._is_pipe_table(lines):
                    break

                has_strong_ing = any(self.is_strong_ingredient(l) for l in lines)
                if saw_instructions and has_strong_ing:
                    break

                # If we already have instructions and hit a standalone non-recipe narrative paragraph
                if saw_instructions:
                    all_notes_or_refs = all(
                        self._is_explicit_note(l) or self._is_reference_line(l) for l in lines
                    )
                    starts_step = bool(self.NUMBERED_STEP_RE.match(lines[0]) or self.COOKING_VERB_RE.search(lines[0]))
                    if not all_notes_or_refs and not starts_step and len(p_str) > 220:
                        break

            collected.extend(lines)
            if any(
                not self.is_strong_ingredient(l)
                and not self._is_unitless_ingredient(l)
                and not self._is_reference_line(l)
                and not self._is_explicit_note(l)
                and not l.startswith("#")
                for l in lines
            ):
                saw_instructions = True

            # Reference line typically ends a recipe
            if idx > start_idx and all(self._is_reference_line(l) for l in lines):
                idx += 1
                break

            idx += 1
            # For single-paragraph recipes (e.g. ingredients + instructions + ref in one block)
            if idx - start_idx == 1 and any(self._is_reference_line(l) for l in lines):
                break

        return collected, idx - start_idx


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
                    "Return JSON with keys: 'profile', 'font_scale' (0.9 to 1.1), 'line_height' (1.4 to 1.6), 'accent_color' (hex like #2563eb or null)."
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
                    font_scale=max(0.85, min(1.25, float(res.get("font_scale", 1.0)))),
                    line_height=max(1.2, min(1.8, float(res.get("line_height", 1.45)))),
                    accent_color=res.get("accent_color")
                )
            except BudgetExceededError as e:
                print(f"[ArtDirector] Budget cap reached, using default design profile: {e}")
            except Exception as e:
                print(f"[ArtDirector] Using default design profile due to: {e}")

        return DesignSpecification(profile=profile, font_scale=1.0, line_height=1.45)


class VisualQualityReviewerAgent:
    """
    Independent Multimodal Visual Quality Reviewer: Inspects rendered EPUB screenshots
    and compares them against source PDF pages when available.
    """
    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash"):
        self.client = client
        self.model = model

    def inspect_rendered_pages(
        self,
        rendered_pages: List[Path],
        original_pdf_pages: Optional[List[Path]] = None
    ) -> List[QualityFinding]:
        findings: List[QualityFinding] = []
        if not rendered_pages:
            return findings

        for p in rendered_pages:
            if p.exists() and p.stat().st_size < 1000:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.VISUAL_QUALITY,
                    description=f"Gerenderte Seite {p.name} ist verdächtig klein oder leer.",
                    evidence=f"Dateigröße: {p.stat().st_size} Bytes"
                ))

        if self.client and self.client.has_key():
            epub_images = [
                b64 for p in rendered_pages[:3]
                if (b64 := VisualRenderer.file_to_base64(p))
            ]
            pdf_images = [
                b64 for p in (original_pdf_pages or [])[:2]
                if (b64 := VisualRenderer.file_to_base64(p))
            ]
            all_images = epub_images + pdf_images
            if all_images:
                try:
                    source_note = (
                        f" The first {len(epub_images)} image(s) are rendered EPUB pages (intro, recipes/tables, figures); "
                        f"the remaining {len(pdf_images)} image(s) are original source PDF pages."
                        if pdf_images
                        else f" These {len(epub_images)} image(s) are rendered EPUB pages (intro, recipes/tables, figures)."
                    )
                    prompt = (
                        "You are an expert typography and visual book reviewer inspecting E-Reader page screenshots."
                        f"{source_note}\n"
                        "Evaluate:\n"
                        "1. Are there orphaned headings (headings at the bottom without content)?\n"
                        "2. Is text spacing natural (no excessive gaps or broken tables/lists)?\n"
                        "3. Are recipe ingredients formatted in compact, readable lists without missing items?\n"
                        "4. If source PDF pages are included, are there obvious missing content blocks or layout regressions?\n"
                        "Return JSON with key 'findings' (list of objects with: 'severity' ('critical'/'major'/'minor'), "
                        "'category', 'description', 'recommended_action'). If visual quality is excellent, return {\"findings\": []}."
                    )
                    messages = [{
                        "role": "user",
                        "content": self.client.build_multimodal_content(prompt, images_base64=all_images)
                    }]
                    res = self.client.call_structured_json(
                        messages=messages,
                        model=self.model,
                        temperature=0.1
                    )
                    items = res if isinstance(res, list) else (res.get("findings", []) if isinstance(res, dict) else [])
                    for item in items:
                        sev = str(item.get("severity", "minor")).lower()
                        severity_val = (
                            Severity.CRITICAL if sev == "critical"
                            else (Severity.MAJOR if sev == "major" else Severity.MINOR)
                        )
                        findings.append(QualityFinding(
                            severity=severity_val,
                            category=FindingCategory.VISUAL_QUALITY,
                            description=item.get("description", "Visuelle Auffälligkeit im E-Reader-Viewport"),
                            recommended_action=item.get("recommended_action")
                        ))
                except BudgetExceededError as e:
                    print(f"[VisualReviewer] Budget cap reached, skipping LLM inspection: {e}")
                except Exception as e:
                    print(f"[VisualReviewer] LLM inspection error: {e}")

        return findings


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

    lines = list(text.splitlines())

    while lines and (not lines[0].strip() or intro_pattern.match(lines[0].strip())):
        lines.pop(0)

    while lines and (not lines[-1].strip() or outro_pattern.match(lines[-1].strip())):
        lines.pop()

    if lines and lines[0].strip().startswith("```"):
        lines.pop(0)
    while lines and (not lines[-1].strip() or lines[-1].strip().startswith("```") or outro_pattern.match(lines[-1].strip())):
        lines.pop()

    while lines and (not lines[0].strip() or intro_pattern.match(lines[0].strip())):
        lines.pop(0)

    cleaned_lines = [l for l in lines if not note_pattern.match(l.strip())]
    return "\n".join(cleaned_lines).strip()


class TranslatorAgent:
    """
    Literary & Technical Translator Agent.
    Translates document content with a shared terminology glossary, anomaly checks,
    and explicit failure reporting (never silent fallbacks).
    """
    def __init__(self, client: Optional[OpenRouterClient] = None, model: str = "google/gemini-2.5-flash", mistral_key: Optional[str] = None):
        self.client = client
        self.model = model
        self.mistral_key = mistral_key or os.environ.get("MISTRAL_API_KEY", "").strip()

    def extract_glossary(self, markdown_text: str) -> List[str]:
        """Extracts up to 25 recurring domain terms / headings for translation consistency."""
        from collections import Counter
        headings = re.findall(r'^#{1,4}\s+(.+)$', markdown_text, flags=re.MULTILINE)
        heading_counts = Counter(h.strip() for h in headings if 2 <= len(h.strip()) <= 50)
        glossary = [term for term, _ in heading_counts.most_common(25)]
        return glossary

    def chunk_text(self, text: str, max_chars: int = 2200) -> List[str]:
        lines = text.split("\n")
        blocks = []
        cur_block = []
        fence_depth = 0

        for line in lines:
            stripped = line.strip()
            if stripped.startswith(":::") and stripped != ":::":
                fence_depth += 1
                cur_block.append(line)
            elif stripped == ":::" and fence_depth > 0:
                fence_depth -= 1
                cur_block.append(line)
                if fence_depth == 0:
                    blocks.append("\n".join(cur_block))
                    cur_block = []
            elif fence_depth == 0 and (stripped.startswith("# ") or stripped.startswith("## ") or stripped.startswith("### ")):
                if cur_block:
                    blocks.append("\n".join(cur_block))
                    cur_block = []
                cur_block.append(line)
            elif fence_depth == 0 and not stripped:
                if cur_block:
                    blocks.append("\n".join(cur_block))
                    cur_block = []
            else:
                cur_block.append(line)

        if cur_block:
            blocks.append("\n".join(cur_block))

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

    def _call_translation_backend(self, sys_prompt: str, chunk: str, temperature: float = 0.1) -> Optional[str]:
        if self.client and self.client.has_key():
            try:
                res = self.client.call_chat(
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": chunk}
                    ],
                    model=self.model,
                    temperature=temperature,
                    max_tokens=4096
                )
                return clean_translation_response(res["content"])
            except BudgetExceededError:
                raise
            except Exception as e:
                print(f"[TranslatorAgent] OpenRouter translation error, trying Mistral fallback: {e}")

        if self.mistral_key:
            try:
                headers = {"Authorization": f"Bearer {self.mistral_key}", "Content-Type": "application/json"}
                payload = {
                    "model": "mistral-small-latest",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": chunk}
                    ],
                    "temperature": temperature,
                    "max_tokens": 4096
                }
                res = requests.post("https://api.mistral.ai/v1/chat/completions", headers=headers, json=payload, timeout=90)
                if res.status_code == 200:
                    return clean_translation_response(res.json()["choices"][0]["message"]["content"])
            except Exception as e:
                print(f"[TranslatorAgent] Mistral translation fallback error: {e}")

        return None

    def translate_chunk(
        self,
        chunk: str,
        target_lang_code: str,
        glossary: Optional[List[str]] = None
    ) -> Tuple[str, str]:
        target_lang_name = LANG_MAP.get(target_lang_code, "German")
        glossary_hint = ""
        if glossary:
            glossary_hint = (
                "\nTERMINOLOGY CONSISTENCY (translate these recurring terms consistently throughout):\n"
                + ", ".join(glossary)
                + "\n"
            )

        sys_prompt = (
            f"You are a professional literary and technical translator. Translate the markdown text into high-quality {target_lang_name}.\n"
            "STRICT REQUIREMENTS:\n"
            "1. Strictly preserve all markdown formatting, headings (#, ##, ###), and fenced divs like '::: {.recipe-container}' or '::: {.heading-group}' and closing ':::'.\n"
            "2. Preserve all Markdown pipe tables (| ... |) without changing column structure.\n"
            "3. DO NOT modify image references like ![...](img-X.jpeg) or attribute blocks like {alt=\"...\"}.\n"
            "4. Preserve all numbers, quantities (g, kg, ml), percentages (%), and temperatures (°C, °F) accurately.\n"
            f"5. Translate terms, ingredient names, and instructions naturally into fluent {target_lang_name}.\n"
            "6. Output ONLY the translated text without commentary, conversational preamble, translator notes, or code fences.\n"
            "7. STRICT FIDELITY: Translate ONLY the provided text sentence by sentence. Never explain, expand, add examples, or invent new content."
            f"{glossary_hint}"
        )

        try:
            out = self._call_translation_backend(sys_prompt, chunk, temperature=0.1)
        except BudgetExceededError:
            return chunk, "failed_fallback"

        if out is None or not out.strip():
            return chunk, "failed_fallback"

        # Length anomaly guard against LLM hallucination or truncation
        if len(chunk) > 120 and (len(out) > 2.2 * len(chunk) or len(out) < 0.35 * len(chunk)):
            retry_prompt = sys_prompt + "\nCRITICAL: Your previous output diverged significantly in length. Translate strictly line by line with ZERO additions or omissions."
            try:
                retry_out = self._call_translation_backend(retry_prompt, chunk, temperature=0.0)
            except BudgetExceededError:
                return out, "length_anomaly"
            if retry_out and retry_out.strip():
                out = retry_out
                if len(out) > 2.2 * len(chunk) or len(out) < 0.35 * len(chunk):
                    return out, "length_anomaly"
            else:
                return out, "length_anomaly"

        return out, "ok"

    def translate_markdown(
        self,
        markdown_text: str,
        target_lang: str,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Tuple[str, List[QualityFinding]]:
        if not target_lang or target_lang in ("none", "original", ""):
            return markdown_text, []
        chunks = self.chunk_text(markdown_text)
        if not chunks:
            return markdown_text, []

        glossary = self.extract_glossary(markdown_text)
        total = len(chunks)
        completed = 0
        results: List[Optional[str]] = [None] * total
        statuses: List[str] = ["ok"] * total

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            future_to_idx = {
                executor.submit(self.translate_chunk, chunk, target_lang, glossary): i
                for i, chunk in enumerate(chunks)
            }
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                text_out, status = future.result()
                results[idx] = text_out
                statuses[idx] = status
                completed += 1
                if progress_callback:
                    try:
                        progress_callback(completed, total)
                    except Exception:
                        pass

        findings: List[QualityFinding] = []
        failed_indices = [i + 1 for i, st in enumerate(statuses) if st == "failed_fallback"]
        anomaly_indices = [i + 1 for i, st in enumerate(statuses) if st == "length_anomaly"]

        if failed_indices:
            findings.append(QualityFinding(
                severity=Severity.MAJOR,
                category=FindingCategory.CONTENT_COVERAGE,
                description=f"{len(failed_indices)} Übersetzungsabschnitt(e) konnten nicht übersetzt werden und blieben im Originaltext.",
                evidence=f"Betroffene Abschnitte: {failed_indices[:10]}"
            ))
        if anomaly_indices:
            findings.append(QualityFinding(
                severity=Severity.MINOR,
                category=FindingCategory.CONTENT_COVERAGE,
                description=f"{len(anomaly_indices)} übersetzte(r) Abschnitt(e) zeigen auffällige Längenabweichungen.",
                evidence=f"Betroffene Abschnitte: {anomaly_indices[:10]}"
            ))

        return "\n\n".join(r for r in results if r is not None), findings
