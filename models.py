"""
Canonical Intermediate Document Model for Agentic Digital Publishing.
Represents the publication structure semantically with full traceability to source OCR.
"""
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import uuid
import html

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
    level: Optional[int] = 1 # for headings
    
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
    
    # Tables
    table_headers: Optional[List[str]] = None
    table_rows: Optional[List[List[str]]] = None
    
    # Figures & Illustrations
    image_id: Optional[str] = None
    image_path: Optional[str] = None
    caption: Optional[str] = None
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
    profile: str = "cookbook" # cookbook, general, novel, technical, compact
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
    raw_ocr_pages: List[Dict[str, Any]] = Field(default_factory=list) # Immutable raw OCR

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
        Converts the canonical document into clean, semantic Markdown with HTML enhancements
        for reflowable EPUB generation via Pandoc.
        """
        lines = []

        for section in self.sections:
            sec_heading = "#" * max(1, min(section.level, 6))
            lines.append(f"{sec_heading} {section.title}\n")

            for b in section.blocks:
                if b.type == BlockType.HEADING:
                    h_level = "#" * max(1, min(b.level or 2, 6))
                    lines.append(f'\n<div class="heading-group">\n{h_level} {b.text}\n</div>\n')

                elif b.type == BlockType.PARAGRAPH:
                    if b.text:
                        lines.append(f"{b.text}\n")

                elif b.type == BlockType.LIST:
                    if b.items:
                        for idx, item in enumerate(b.items):
                            prefix = f"{idx + 1}." if b.is_ordered else "-"
                            lines.append(f"{prefix} {item}")
                        lines.append("")

                elif b.type == BlockType.RECIPE:
                    # Render structured recipe with semantic classes
                    r_lines = ['\n<div class="recipe-container">']
                    if b.recipe_title:
                        r_lines.append(f'  <div class="heading-group"><h3 class="recipe-title">{html.escape(b.recipe_title)}</h3></div>')
                    
                    if b.recipe_yield:
                        r_lines.append(f'  <p class="recipe-yield"><strong>Ertrag / Portionen:</strong> {html.escape(b.recipe_yield)}</p>')
                    
                    if b.ingredients:
                        r_lines.append('  <ul class="ingredients">')
                        for ing in b.ingredients:
                            r_lines.append(f'    <li class="ingredient-item">{html.escape(ing.raw_text)}</li>')
                        r_lines.append('  </ul>')
                    
                    if b.instructions:
                        r_lines.append('  <div class="instructions">')
                        for inst in b.instructions:
                            r_lines.append(f'    <p>{html.escape(inst)}</p>')
                        r_lines.append('  </div>')
                    
                    if b.recipe_notes:
                        r_lines.append(f'  <div class="recipe-notes"><p><em>{html.escape(b.recipe_notes)}</em></p></div>')
                    
                    if b.recipe_references:
                        r_lines.append(f'  <div class="recipe-reference"><p><small>{html.escape(b.recipe_references)}</small></p></div>')

                    r_lines.append('</div>\n')
                    lines.append("\n".join(r_lines))

                elif b.type == BlockType.FIGURE:
                    img_ref = b.image_id or b.image_path or ""
                    caption_text = b.caption or ""
                    
                    if b.is_composite_figure:
                        fig_md = [
                            '\n::: {.composite-figure}',
                            f'![{caption_text}]({img_ref})'
                        ]
                        if b.composite_subcomponents:
                            for sub in b.composite_subcomponents:
                                fig_md.append(f'\n*{sub}*')
                        fig_md.append(':::\n')
                        lines.append("\n".join(fig_md))
                    else:
                        if caption_text:
                            lines.append(f'\n![{caption_text}]({img_ref})\n')
                        else:
                            lines.append(f'\n![]({img_ref})\n')

                elif b.type == BlockType.TABLE:
                    t_lines = ['\n<div class="table-container">\n<table class="book-table">']
                    if b.table_headers:
                        t_lines.append("  <thead><tr>")
                        for h in b.table_headers:
                            t_lines.append(f"    <th>{html.escape(h)}</th>")
                        t_lines.append("  </tr></thead>")
                    if b.table_rows:
                        t_lines.append("  <tbody>")
                        for row in b.table_rows:
                            t_lines.append("    <tr>")
                            for cell in row:
                                t_lines.append(f"      <td>{html.escape(cell)}</td>")
                            t_lines.append("    </tr>")
                        t_lines.append("  </tbody>")
                    t_lines.append("</table>\n</div>\n")
                    lines.append("\n".join(t_lines))

                elif b.type == BlockType.CALLOUT:
                    lines.append(f'\n<div class="callout">\n{b.text}\n</div>\n')

                elif b.type == BlockType.REFERENCE:
                    lines.append(f'<p class="reference-item">{b.text}</p>\n')

                elif b.type == BlockType.PAGE_BREAK:
                    lines.append('\n<div class="page-break"></div>\n')

        return "\n".join(lines)
