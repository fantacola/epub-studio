"""
Canonical Intermediate Document Model for Agentic Digital Publishing.
Represents the publication structure semantically with full traceability to source OCR.
"""
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import re
import uuid

TECH_FILENAME_RE = re.compile(r'^img-\d+\.(?:jpe?g|png|webp)$', re.IGNORECASE)


def _is_technical_filename(text: Optional[str]) -> bool:
    return bool(text and TECH_FILENAME_RE.match(text.strip()))


def _clean_table_cell(cell: str) -> str:
    return re.sub(r'\s+', ' ', (cell or "").replace("|", r"\|")).strip()


class Severity(str, Enum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


class FindingCategory(str, Enum):
    TECHNICAL = "technical"
    TYPOGRAPHY = "typography"
    HEADING_HIERARCHY = "heading_hierarchy"
    READING_ORDER = "reading_order"
    NUMERICAL_INTEGRITY = "numerical_integrity"
    CONTENT_COVERAGE = "content_coverage"
    IMAGE_CAPTION = "image_caption"
    RECIPE_STRUCTURE = "recipe_structure"
    PAGINATION = "pagination"
    VISUAL_QUALITY = "visual_quality"
    ARTIFACT_REMOVAL = "artifact_removal"


class QualityFinding(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    severity: Severity
    category: FindingCategory
    description: str
    evidence: Optional[str] = None
    affected_block_ids: List[str] = Field(default_factory=list)
    recommended_action: Optional[str] = None
    resolved: bool = False
    resolution_note: Optional[str] = None


class SourceReference(BaseModel):
    page_num: int
    bbox: Optional[List[float]] = None
    raw_snippet: Optional[str] = None


class IngredientItem(BaseModel):
    raw_text: str
    quantity: Optional[str] = None
    unit: Optional[str] = None
    name: str
    note: Optional[str] = None


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    RECIPE = "recipe"
    TABLE = "table"
    FIGURE = "figure"
    CALLOUT = "callout"
    REFERENCE = "reference"
    PAGE_BREAK = "page_break"


class ContentBlock(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    type: BlockType
    text: Optional[str] = None
    level: Optional[int] = 1  # for headings

    # Lists
    items: Optional[List[str]] = None
    is_ordered: bool = False

    # Recipes
    recipe_title: Optional[str] = None
    recipe_yield: Optional[str] = None
    ingredients: Optional[List[IngredientItem]] = None
    instructions: Optional[List[str]] = None
    recipe_notes: Optional[str] = None
    recipe_variations: Optional[List[str]] = None
    recipe_references: Optional[str] = None
    recipe_elements: Optional[List[Dict[str, Any]]] = None

    # Tables
    table_headers: Optional[List[str]] = None
    table_rows: Optional[List[List[str]]] = None

    # Figures & Illustrations
    image_id: Optional[str] = None
    image_path: Optional[str] = None
    caption: Optional[str] = None
    alt_text: Optional[str] = None
    is_composite_figure: bool = False
    composite_subcomponents: Optional[List[str]] = None

    # Metadata & Quality
    source_ref: Optional[SourceReference] = None
    confidence: float = 1.0
    css_classes: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Section(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    title: str
    level: int = 1
    blocks: List[ContentBlock] = Field(default_factory=list)


class DesignSpecification(BaseModel):
    profile: str = "cookbook"  # cookbook, general, novel, technical, compact
    font_scale: float = 1.0
    line_height: float = 1.45
    heading_style: str = "modern"
    keep_together_rules: bool = True
    accent_color: Optional[str] = None
    custom_css: Optional[str] = None


class PublicationMetadata(BaseModel):
    title: str
    author: str = "Unbekannt"
    language: str = "de"
    doc_type: str = "cookbook"
    created_at: Optional[str] = None
    total_pages: int = 0
    total_images: int = 0
    identifier: Optional[str] = None


class CanonicalDocument(BaseModel):
    metadata: PublicationMetadata
    design: DesignSpecification = Field(default_factory=DesignSpecification)
    sections: List[Section] = Field(default_factory=list)
    findings: List[QualityFinding] = Field(default_factory=list)
    raw_ocr_pages: List[Dict[str, Any]] = Field(default_factory=list)  # Immutable raw OCR

    def get_all_blocks(self) -> List[ContentBlock]:
        blocks = []
        for s in self.sections:
            blocks.extend(s.blocks)
        return blocks

    def find_block(self, block_id: str) -> Optional[ContentBlock]:
        for s in self.sections:
            for b in s.blocks:
                if b.id == block_id:
                    return b
        return None

    def remove_block(self, block_id: str) -> bool:
        for s in self.sections:
            for i, b in enumerate(s.blocks):
                if b.id == block_id:
                    s.blocks.pop(i)
                    return True
        return False

    def to_markdown(self) -> str:
        """
        Converts the canonical document into pure, semantic Pandoc Markdown
        with fenced divs and native pipe tables (zero raw HTML) for EPUB3.
        """
        lines = []

        for section in self.sections:
            sec_heading = "#" * max(1, min(section.level, 6))
            lines.append(f"{sec_heading} {section.title}\n")

            idx = 0
            blocks = section.blocks
            n_blocks = len(blocks)
            while idx < n_blocks:
                b = blocks[idx]
                if b.type == BlockType.HEADING:
                    if not (b.text and b.text.strip()):
                        idx += 1
                        continue
                    h_level = "#" * max(1, min(b.level or 2, 6))
                    next_b = blocks[idx + 1] if idx + 1 < n_blocks else None
                    if next_b and next_b.type == BlockType.PARAGRAPH and next_b.text and len(next_b.text) <= 420:
                        lines.append(f'\n::: {{.heading-group}}\n{h_level} {b.text}\n\n{next_b.text}\n:::\n')
                        idx += 2
                        continue
                    if next_b and next_b.type == BlockType.LIST and next_b.items and 1 <= len(next_b.items) <= 5:
                        list_lines = []
                        for li_idx, item in enumerate(next_b.items):
                            prefix = f"{li_idx + 1}." if next_b.is_ordered else "-"
                            list_lines.append(f"{prefix} {item}")
                        lines.append(
                            f'\n::: {{.heading-group}}\n{h_level} {b.text}\n\n' + "\n".join(list_lines) + "\n:::\n"
                        )
                        idx += 2
                        continue
                    lines.append(f'\n{h_level} {b.text}\n')
                    idx += 1
                    continue

                elif b.type == BlockType.PARAGRAPH:
                    if b.text:
                        lines.append(f"{b.text}\n")

                elif b.type == BlockType.LIST:
                    if b.items:
                        for li_idx, item in enumerate(b.items):
                            prefix = f"{li_idx + 1}." if b.is_ordered else "-"
                            lines.append(f"{prefix} {item}")
                        lines.append("")

                elif b.type == BlockType.RECIPE:
                    r_lines = ['\n::: {.recipe-container}']

                    if b.recipe_elements:
                        elem_start = 0
                        if b.recipe_title:
                            first_elem = b.recipe_elements[0] if b.recipe_elements else None
                            if first_elem and first_elem.get("kind") == "ingredients" and 1 <= len(first_elem.get("items") or []) <= 8:
                                grp = [f'::: {{.heading-group}}\n### {b.recipe_title}\n']
                                if b.recipe_yield:
                                    grp.append(f'*Ertrag / Portionen: {b.recipe_yield}*\n')
                                for item in first_elem["items"]:
                                    grp.append(f'- {item}')
                                grp.append(':::\n')
                                r_lines.append("\n".join(grp))
                                elem_start = 1
                            else:
                                r_lines.append(f'### {b.recipe_title}\n')
                                if b.recipe_yield:
                                    r_lines.append(f'*Ertrag / Portionen: {b.recipe_yield}*\n')
                        elif b.recipe_yield:
                            r_lines.append(f'*Ertrag / Portionen: {b.recipe_yield}*\n')

                        for elem in b.recipe_elements[elem_start:]:
                            kind = elem.get("kind")
                            if kind == "ingredients":
                                items = elem.get("items") or []
                                for item in items:
                                    r_lines.append(f'- {item}')
                                if items:
                                    r_lines.append('')
                            elif kind == "instruction":
                                text = elem.get("text", "").strip()
                                if text:
                                    r_lines.append(f'{text}\n')
                            elif kind == "note":
                                text = elem.get("text", "").strip()
                                if text:
                                    r_lines.append(f'::: {{.recipe-note}}\n{text}\n:::\n')
                            elif kind == "reference":
                                text = elem.get("text", "").strip()
                                if text:
                                    r_lines.append(f'::: {{.recipe-ref}}\n{text}\n:::\n')
                    else:
                        ing_rendered_in_group = False
                        if b.recipe_title:
                            if b.ingredients and 1 <= len(b.ingredients) <= 8:
                                grp = [f'::: {{.heading-group}}\n### {b.recipe_title}\n']
                                if b.recipe_yield:
                                    grp.append(f'*Ertrag / Portionen: {b.recipe_yield}*\n')
                                for ing in b.ingredients:
                                    grp.append(f'- {ing.raw_text}')
                                grp.append(':::\n')
                                r_lines.append("\n".join(grp))
                                ing_rendered_in_group = True
                            else:
                                r_lines.append(f'### {b.recipe_title}\n')
                                if b.recipe_yield:
                                    r_lines.append(f'*Ertrag / Portionen: {b.recipe_yield}*\n')
                        elif b.recipe_yield:
                            r_lines.append(f'*Ertrag / Portionen: {b.recipe_yield}*\n')

                        if b.ingredients and not ing_rendered_in_group:
                            for ing in b.ingredients:
                                r_lines.append(f'- {ing.raw_text}')
                            r_lines.append('')

                        if b.instructions:
                            for inst in b.instructions:
                                r_lines.append(f'{inst}\n')

                        if b.recipe_notes:
                            r_lines.append(f'::: {{.recipe-note}}\n{b.recipe_notes}\n:::\n')

                        if b.recipe_references:
                            r_lines.append(f'::: {{.recipe-ref}}\n{b.recipe_references}\n:::\n')

                    r_lines.append(':::\n')
                    lines.append("\n".join(r_lines))

                elif b.type == BlockType.FIGURE:
                    img_ref = b.image_id or b.image_path or ""
                    clean_caption = (b.caption or "").strip()
                    if _is_technical_filename(clean_caption):
                        clean_caption = ""

                    if clean_caption:
                        img_md = f'![{clean_caption}]({img_ref})'
                    else:
                        alt = (b.alt_text or "").strip()
                        if not alt or _is_technical_filename(alt):
                            alt = "Illustration"
                        alt_escaped = alt.replace('"', '&quot;')
                        img_md = f'![]({img_ref}){{alt="{alt_escaped}"}}'

                    if b.is_composite_figure:
                        fig_md = ['\n::: {.composite-figure}', img_md]
                        if b.composite_subcomponents:
                            for sub in b.composite_subcomponents:
                                fig_md.append(f'\n*{sub}*')
                        fig_md.append(':::\n')
                        lines.append("\n".join(fig_md))
                    else:
                        lines.append(f'\n{img_md}\n')

                elif b.type == BlockType.TABLE:
                    headers = list(b.table_headers or [])
                    rows = [list(r) for r in (b.table_rows or [])]
                    num_cols = max([len(headers)] + [len(r) for r in rows] + [0])
                    if num_cols > 0:
                        if not headers:
                            headers = [""] * num_cols
                        elif len(headers) < num_cols:
                            headers.extend([""] * (num_cols - len(headers)))

                        t_lines = ['\n::: {.table-container}']
                        t_lines.append("| " + " | ".join(_clean_table_cell(h) for h in headers[:num_cols]) + " |")
                        t_lines.append("| " + " | ".join("---" for _ in range(num_cols)) + " |")
                        for row in rows:
                            padded = row[:num_cols] + [""] * max(0, num_cols - len(row))
                            t_lines.append("| " + " | ".join(_clean_table_cell(c) for c in padded) + " |")
                        t_lines.append(":::\n")
                        lines.append("\n".join(t_lines))

                elif b.type == BlockType.CALLOUT:
                    if b.text:
                        lines.append(f'\n::: {{.callout}}\n{b.text}\n:::\n')

                elif b.type == BlockType.REFERENCE:
                    if b.text:
                        lines.append(f'\n::: {{.reference-item}}\n{b.text}\n:::\n')

                elif b.type == BlockType.PAGE_BREAK:
                    lines.append('\n::: {.page-break}\n:::\n')

                idx += 1

        return "\n".join(lines)
