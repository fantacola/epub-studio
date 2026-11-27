"""
Deterministic Document Preprocessing, OCR Caching, and PDF Outline Extraction.
Handles running headers/footers generically, printed TOCs, de-hyphenation,
and cross-page paragraph merging without book-specific hardcoding.
"""
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STANDALONE_PAGE_NUM_RE = re.compile(
    r'^\s*(?:page|seite|p\.?|s\.?)?\s*\d{1,4}(?:\s*(?:of|von|/)\s*\d{1,4})?\s*$',
    re.IGNORECASE,
)

STATIC_TOC_HEADER_RE = re.compile(
    r'^#{1,3}\s*(?:\*{1,2})?(?:table\s+of\s+contents|contents|inhaltsverzeichnis)(?:\*{1,2})?\s*$',
    re.IGNORECASE,
)

DOT_LEADER_LINE_RE = re.compile(r'^.{2,}\.{2,}\s*\d{1,4}\s*$')
SUSPENDED_CONJUNCTION_RE = re.compile(r'^(?:und|oder|bzw\.?|and|or|to)\b', re.IGNORECASE)
DEHYPHENATE_RE = re.compile(r'([A-Za-zÄÖÜäöüß]{2,})-\n([a-zäöüß]{2,})')
NON_PROSE_START_RE = re.compile(r'^(?:#|\||!\[|-\s|\*\s|•\s|:::|<|\d+[\.\)]\s)')
TERMINAL_PUNCT_RE = re.compile(r'[.!?:…"\'”»\)\]]\s*$')
PROSE_LOWER_START_RE = re.compile(r'^[a-zäöüß]')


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


def save_ocr_cache(file_path: Path, ocr_data: Dict[str, Any], cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    file_hash = compute_file_hash(file_path)
    cache_file = cache_dir / f"{file_hash}.json"
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(ocr_data, f, ensure_ascii=False)


def _normalize_hf_line(line: str) -> str:
    cleaned = line.strip().strip("#*_").strip()
    cleaned = re.sub(r'\s+', ' ', cleaned).lower()
    return re.sub(r'\d+', '#', cleaned)


def strip_running_headers_footers(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generically removes standalone page numbers and repeating running headers/footers.
    Any normalized line occurring in the top 3 or bottom 3 non-empty lines of
    >30% of pages (and >=3 pages) is stripped from those boundary positions.
    """
    if not pages:
        return []

    page_lines: List[List[str]] = [
        (p.get("markdown") or "").splitlines() for p in pages
    ]

    repeating_patterns = set()
    n_pages = len(pages)
    if n_pages >= 4:
        candidate_counts: Counter = Counter()
        for lines in page_lines:
            non_empty = [l for l in lines if l.strip() and not STANDALONE_PAGE_NUM_RE.match(l.strip())]
            boundary = non_empty[:2] + non_empty[-2:]
            seen_on_page = set()
            for l in boundary:
                if len(l.strip()) > 140:
                    continue
                norm = _normalize_hf_line(l)
                if len(norm) >= 4 and norm not in seen_on_page:
                    seen_on_page.add(norm)
                    candidate_counts[norm] += 1

        threshold = max(3, int(n_pages * 0.30) + (1 if (n_pages * 0.30) % 1 > 0 else 0))
        repeating_patterns = {
            norm for norm, count in candidate_counts.items() if count >= threshold
        }

    cleaned_pages: List[Dict[str, Any]] = []
    for page_idx, (page, lines) in enumerate(zip(pages, page_lines)):
        non_empty_all = [idx for idx, l in enumerate(lines) if l.strip()]
        non_empty_non_num = [
            idx for idx in non_empty_all if not STANDALONE_PAGE_NUM_RE.match(lines[idx].strip())
        ]
        boundary_num = set(non_empty_all[:2] + non_empty_all[-2:])
        boundary_hf = set(non_empty_non_num[:2] + non_empty_non_num[-2:])

        kept_lines = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if idx in boundary_num and STANDALONE_PAGE_NUM_RE.match(stripped):
                continue
            if idx in boundary_hf and repeating_patterns and len(stripped) <= 140:
                # Preserve the primary H1 title on the first page
                if page_idx == 0 and stripped.startswith("# "):
                    kept_lines.append(line)
                    continue
                if _normalize_hf_line(line) in repeating_patterns:
                    continue
            kept_lines.append(line)

        new_page = dict(page)
        new_md = re.sub(r'\n{3,}', '\n\n', "\n".join(kept_lines)).strip()
        new_page["markdown"] = new_md
        cleaned_pages.append(new_page)

    return cleaned_pages


def strip_static_toc(text: str) -> str:
    """
    Removes printed static Table of Contents sections when followed by a markdown
    table of page numbers or dot-leader TOC lines.
    """
    if not text:
        return ""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    out = []
    i = 0
    n = len(paragraphs)

    while i < n:
        p = paragraphs[i]
        lines = [l.strip() for l in p.splitlines() if l.strip()]
        if lines and STATIC_TOC_HEADER_RE.match(lines[0]):
            # Check if remainder of this paragraph or next paragraph is a TOC table or dot-leaders
            rest_lines = lines[1:]
            is_toc_block = False
            if rest_lines:
                table_or_dots = sum(
                    1 for l in rest_lines
                    if (l.startswith("|") and l.endswith("|")) or DOT_LEADER_LINE_RE.match(l)
                )
                if table_or_dots >= max(1, len(rest_lines) // 2):
                    is_toc_block = True

            if not is_toc_block and len(lines) == 1 and i + 1 < n:
                next_lines = [l.strip() for l in paragraphs[i + 1].splitlines() if l.strip()]
                if next_lines and all(
                    (l.startswith("|") and l.endswith("|")) or DOT_LEADER_LINE_RE.match(l)
                    for l in next_lines
                ):
                    i += 2
                    continue

            if is_toc_block:
                i += 1
                continue

        out.append(p)
        i += 1

    return "\n\n".join(out)


def dehyphenate_text(text: str) -> str:
    """
    Repairs soft hyphens and line-break word hyphenation while preserving
    German/English suspended hyphens (e.g. 'Obst- und Gemüse').
    """
    if not text:
        return ""
    text = text.replace("\u00ad\n", "").replace("\u00ad", "")

    def _replace(match: re.Match) -> str:
        left, right = match.group(1), match.group(2)
        if SUSPENDED_CONJUNCTION_RE.match(right):
            return f"{left}- {right}"
        return f"{left}{right}"

    return DEHYPHENATE_RE.sub(_replace, text)


def _is_plain_prose(para: str) -> bool:
    stripped = para.strip()
    if not stripped:
        return False
    return not NON_PROSE_START_RE.match(stripped)


def merge_cross_page_paragraphs(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Merges paragraphs split across consecutive PDF page boundaries when the trailing
    paragraph lacks terminal punctuation and the following page begins mid-sentence.
    """
    if not pages:
        return []

    page_paras: List[List[str]] = [
        [p.strip() for p in (pg.get("markdown") or "").split("\n\n") if p.strip()]
        for pg in pages
    ]

    for i in range(len(page_paras) - 1):
        if not page_paras[i]:
            continue
        # Find the next non-empty page (typically i + 1)
        j = i + 1
        while j < len(page_paras) and not page_paras[j]:
            j += 1
        if j >= len(page_paras):
            break

        last_p = page_paras[i][-1]
        next_p = page_paras[j][0]

        if not (_is_plain_prose(last_p) and _is_plain_prose(next_p)):
            continue
        if TERMINAL_PUNCT_RE.search(last_p):
            continue

        ends_with_hyphen = last_p.endswith("-") and len(last_p) >= 3 and last_p[-2].isalpha()
        ends_with_comma_semi = last_p.endswith((",", ";"))
        starts_lower = bool(PROSE_LOWER_START_RE.match(next_p))

        if starts_lower or ends_with_hyphen or ends_with_comma_semi:
            if ends_with_hyphen:
                if SUSPENDED_CONJUNCTION_RE.match(next_p):
                    merged = f"{last_p} {next_p}"
                else:
                    merged = f"{last_p[:-1]}{next_p}"
            else:
                merged = f"{last_p} {next_p}"
            page_paras[i][-1] = merged
            page_paras[j].pop(0)

    merged_pages: List[Dict[str, Any]] = []
    for page, paras in zip(pages, page_paras):
        new_page = dict(page)
        new_page["markdown"] = "\n\n".join(paras)
        merged_pages.append(new_page)

    return merged_pages


def preprocess_pages(pages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """
    Runs the full deterministic preprocessing pipeline:
    1. Generic running header/footer & page number removal
    2. Static printed TOC removal & de-hyphenation per page
    3. Cross-page paragraph merging
    Returns (cleaned_pages, cleaned_source_text).
    """
    if not pages:
        return [], ""

    step1 = strip_running_headers_footers(pages)
    step2: List[Dict[str, Any]] = []
    for p in step1:
        md = strip_static_toc(p.get("markdown") or "")
        md = dehyphenate_text(md)
        np = dict(p)
        np["markdown"] = md
        step2.append(np)

    merged_pages = merge_cross_page_paragraphs(step2)
    cleaned_source_text = "\n\n".join(
        p["markdown"] for p in merged_pages if (p.get("markdown") or "").strip()
    )
    return merged_pages, cleaned_source_text


def extract_pdf_outline(pdf_path: Optional[Path]) -> List[Tuple[int, str]]:
    """
    Extracts the embedded PDF outline (bookmarks) via pdftohtml XML when available.
    Returns a list of (level, title) tuples, or [] if no outline exists.
    """
    if not pdf_path or not Path(pdf_path).exists():
        return []

    try:
        res = subprocess.run(
            ["pdftohtml", "-i", "-stdout", "-xml", str(pdf_path)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if res.returncode != 0 or "<outline>" not in res.stdout:
            return []

        match = re.search(r'<outline>[\s\S]*?</outline>', res.stdout)
        if not match:
            return []

        root = ET.fromstring(match.group(0))
        outline: List[Tuple[int, str]] = []

        def _walk(node: ET.Element, level: int) -> None:
            for child in node:
                if child.tag == "item":
                    title = (child.text or "").strip()
                    if title:
                        outline.append((min(level, 4), title))
                    _walk(child, level + 1)
                elif child.tag == "outline":
                    _walk(child, level)

        _walk(root, 1)
        return outline
    except Exception:
        return []
