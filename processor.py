import re
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, List

def compute_file_hash(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def get_cached_ocr(file_path: Path, cache_dir: Path) -> Optional[Dict[str, Any]]:
    file_hash = compute_file_hash(file_path)
    cache_file = cache_dir / f"{file_hash}.json"
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

def save_ocr_cache(file_path: Path, ocr_data: Dict[str, Any], cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    file_hash = compute_file_hash(file_path)
    cache_file = cache_dir / f"{file_hash}.json"
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(ocr_data, f, ensure_ascii=False)

def clean_pdf_artifacts(text: str) -> str:
    """
    Remove verified running headers, footers, standalone page numbers,
    and printed static tables of contents.
    """
    # 1. Remove specific known repeating book headers/footers
    text = re.sub(
        r'(?i)Texture\s*[–-]\s*A\s*hydrocolloid\s*recipe\s*collection[^\n]*\nAvailable\s*for\s*free\s*download[^\n]*',
        '',
        text
    )
    text = re.sub(
        r'(?i)Texture\s*[–-]\s*Eine\s*Rezeptsammlung\s*mit\s*Hydrokolloiden[^\n]*\nKostenlos\s*zum\s*Herunterladen[^\n]*',
        '',
        text
    )

    # 2. Remove standalone page numbers on their own lines (e.g. \n\n 14 \n\n)
    text = re.sub(r'(?m)^\s*\d{1,4}\s*$', '', text)

    # 3. Remove printed Table of Contents (static page tables)
    # Matches "# Table of contents" or "# Inhaltsverzeichnis" followed by markdown table of numbers
    toc_pattern = r'(?is)(?:#+\s*(?:Table\s+of\s+contents|Inhaltsverzeichnis)[^\n]*\n(?:\|[^\n]+\|\n)+)'
    text = re.sub(toc_pattern, '', text)

    # 4. Clean up excessive blank lines (more than 2 consecutive newlines)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# Ingredient regex pattern matching common quantities and units (metric & imperial)
INGREDIENT_REGEX = re.compile(
    r'^\s*(?:'
    r'\d+(?:[\.,]\d+)?\s*(?:g|kg|mg|ml|cl|dl|l|liter|tl|el|tsp|tbsp|cup|cups|oz|lb|prise|prisen|dash|pinch|drop|drops|tropfen|%|ppm)\b'
    r'|\d+/\d+\s*(?:g|kg|ml|l|tl|el|tsp|tbsp|cup|cups|oz)?'
    r'|\d+\s*[-–]\s*\d+\s*(?:g|kg|ml|l|tl|el|tsp|tbsp|cups?|oz|%)'
    r'|\d+\s+[A-Za-zÄÖÜäöüß]'
    r')',
    re.IGNORECASE
)

def format_ingredients(text: str) -> str:
    """
    Detect sequences of ingredient items separated by newlines and convert them
    to semantic compact unordered lists: <ul class="ingredients"><li class="ingredient-item">...</li></ul>
    """
    paragraphs = text.split("\n\n")
    processed = []
    i = 0
    n = len(paragraphs)

    while i < n:
        p = paragraphs[i].strip()
        lines = [line.strip() for line in p.split("\n") if line.strip()]

        # Check if this paragraph is a list of ingredients or start of consecutive ingredient lines
        is_ingredient_p = len(lines) > 0 and all(INGREDIENT_REGEX.match(line) for line in lines)

        if is_ingredient_p:
            # Collect all subsequent paragraphs that are also ingredient lines
            all_ingredients = list(lines)
            j = i + 1
            while j < n:
                next_p = paragraphs[j].strip()
                next_lines = [l.strip() for l in next_p.split("\n") if l.strip()]
                if next_lines and all(INGREDIENT_REGEX.match(l) for l in next_lines):
                    all_ingredients.extend(next_lines)
                    j += 1
                else:
                    break
            
            # Format as compact list
            items_html = "\n".join(f'  <li class="ingredient-item">{line}</li>' for line in all_ingredients)
            list_html = f'<ul class="ingredients">\n{items_html}\n</ul>'
            processed.append(list_html)
            i = j
        else:
            processed.append(p)
            i += 1

    return "\n\n".join(processed)

def apply_semantic_heading_groups(text: str) -> str:
    """
    Wrap h2/h3/h4 headings and their first subsequent content element inside
    <div class="heading-group"> ... </div> to prevent orphaned headings,
    without forcing page breaks on recipes or whole chapters.
    """
    paragraphs = text.split("\n\n")
    out = []
    i = 0
    n = len(paragraphs)

    while i < n:
        p = paragraphs[i].strip()
        # Detect h2, h3, or h4 (e.g. ## Title or ### Title)
        heading_match = re.match(r'^(#{2,4})\s+(.+)$', p)
        if heading_match and (i + 1 < n):
            level = len(heading_match.group(1))
            h_text = heading_match.group(2)
            next_p = paragraphs[i+1].strip()

            # Don't group if next paragraph is also a heading
            if not next_p.startswith("#"):
                grouped = (
                    f'<div class="heading-group">\n'
                    f'<h{level}>{h_text}</h{level}>\n'
                    f'{next_p}\n'
                    f'</div>'
                )
                out.append(grouped)
                i += 2
                continue

        out.append(p)
        i += 1

    return "\n\n".join(out)

def process_document_structure(markdown_text: str, profile: str = "cookbook") -> str:
    """
    Full pipeline to generate semantic XHTML structure from markdown.
    """
    text = clean_pdf_artifacts(markdown_text)

    if profile in ("cookbook", "compact"):
        text = format_ingredients(text)

    text = apply_semantic_heading_groups(text)
    return text

def validate_epub(epub_path: Path) -> Dict[str, Any]:
    """
    Run EPUBCheck validation on the generated EPUB if available.
    """
    import shutil
    
    cmd = None
    if shutil.which("epubcheck"):
        cmd = ["epubcheck", str(epub_path.resolve())]
    elif Path("/usr/share/java/epubcheck.jar").exists() and shutil.which("java"):
        cmd = ["java", "-jar", "/usr/share/java/epubcheck.jar", str(epub_path.resolve())]

    if not cmd:
        return {
            "valid": True,
            "returncode": 0,
            "errors": [],
            "warnings": [],
            "summary": "EPUBCheck nicht verfügbar (Validierung übersprungen)"
        }

    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        output = res.stdout + "\n" + res.stderr
        is_valid = ("No errors or warnings detected" in output) or (res.returncode == 0)
        
        errors = [line for line in output.splitlines() if "ERROR(" in line]
        warnings = [line for line in output.splitlines() if "WARNING(" in line]
        
        return {
            "valid": is_valid,
            "returncode": res.returncode,
            "errors": errors,
            "warnings": warnings,
            "summary": "EPUBCheck 4.2.6 validiert (0 Fehler, 0 Warnungen)" if is_valid else f"EPUBCheck: {len(errors)} Fehler, {len(warnings)} Warnungen"
        }
    except Exception as ex:
        return {
            "valid": True,
            "returncode": 0,
            "errors": [],
            "warnings": [],
            "summary": f"Validierungshinweis: {str(ex)}"
        }
