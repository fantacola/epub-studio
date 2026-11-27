"""
Deterministic Document Preprocessing, OCR Caching, PDF Text-Layer & Outline Extraction.
Handles running headers/footers generically without ever stripping headings,
logs removed lines, repairs hyphenation, merges cross-page paragraphs,
and extracts nested PDF outlines and digital text layers via Poppler.
"""
import base64
import hashlib
import json
import re
import subprocess
import tempfile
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
    cleaned = line.strip().strip("*_").strip()
    cleaned = re.sub(r'\s+', ' ', cleaned).lower()
    return re.sub(r'\d+', '#', cleaned)


HF_ALLOWED_PUNCT_RE = re.compile(
    r'(?:page|seite|chapter|kapitel|copyright|©|rights\s+reserved|http://|https://|www\.)',
    re.IGNORECASE,
)


def _is_hf_candidate(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return False
    if len(stripped) > 140:
        return False
    if STANDALONE_PAGE_NUM_RE.match(stripped):
        return False
    # Never strip prose sentences ending in terminal punctuation unless clearly metadata/URL/page label
    if stripped.endswith((".", "!", "?")) and not HF_ALLOWED_PUNCT_RE.search(stripped):
        return False
    return True


def strip_running_headers_footers_with_log(
    pages: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Generically removes standalone page numbers and repeating running headers/footers.
    Safeguards:
    - Lines starting with '#' (headings) are NEVER counted or stripped.
    - Only the very first and very last non-empty (non-page-number) lines of each page
      are considered primary header/footer candidates (plus an optional 2nd line immediately
      following a stripped primary running header).
    - Every removed line is logged for transparency and gate auditing.
    """
    if not pages:
        return [], {
            "removed_lines": [],
            "removed_lines_count": 0,
            "removed_patterns": [],
            "removed_words": 0,
            "total_raw_words": 0,
            "removed_word_ratio": 0.0,
        }

    page_lines: List[List[str]] = [(p.get("markdown") or "").splitlines() for p in pages]
    total_raw_words = sum(len(re.findall(r'\w+', "\n".join(lines))) for lines in page_lines)

    n_pages = len(pages)
    primary_patterns = set()
    secondary_header_patterns = set()

    # Precompute boundary indices per page
    page_boundaries: List[Dict[str, Any]] = []
    for lines in page_lines:
        non_empty = [idx for idx, l in enumerate(lines) if l.strip()]
        first_idx = non_empty[0] if non_empty else None
        last_idx = non_empty[-1] if non_empty else None

        rem_indices = [
            idx for idx in non_empty
            if not (idx in (first_idx, last_idx) and STANDALONE_PAGE_NUM_RE.match(lines[idx].strip()))
        ]
        head1 = rem_indices[0] if rem_indices else None
        head2 = rem_indices[1] if len(rem_indices) >= 2 else None
        foot1 = rem_indices[-1] if rem_indices and rem_indices[-1] != head1 else None

        page_boundaries.append({
            "first_idx": first_idx,
            "last_idx": last_idx,
            "head1": head1,
            "head2": head2,
            "foot1": foot1,
        })

    if n_pages >= 4:
        threshold = max(3, int(n_pages * 0.30) + (1 if (n_pages * 0.30) % 1 > 0 else 0))

        # Pass 1: primary boundary lines (first & last non-page-number lines)
        primary_counts: Counter = Counter()
        for lines, b in zip(page_lines, page_boundaries):
            seen_on_page = set()
            for idx in (b["head1"], b["foot1"]):
                if idx is None:
                    continue
                if _is_hf_candidate(lines[idx]):
                    norm = _normalize_hf_line(lines[idx])
                    if len(norm) >= 4 and norm not in seen_on_page:
                        seen_on_page.add(norm)
                        primary_counts[norm] += 1

        primary_patterns = {norm for norm, count in primary_counts.items() if count >= threshold}

        # Pass 2: secondary running-header line ONLY when head1 matched a primary running header
        if primary_patterns:
            sec_counts: Counter = Counter()
            for lines, b in zip(page_lines, page_boundaries):
                h1, h2 = b["head1"], b["head2"]
                if h1 is None or h2 is None or h2 == b["foot1"]:
                    continue
                if _is_hf_candidate(lines[h1]) and _normalize_hf_line(lines[h1]) in primary_patterns:
                    if _is_hf_candidate(lines[h2]):
                        norm2 = _normalize_hf_line(lines[h2])
                        if len(norm2) >= 4:
                            sec_counts[norm2] += 1

            secondary_header_patterns = {
                norm for norm, count in sec_counts.items() if count >= threshold
            }

    removed_lines: List[Dict[str, Any]] = []
    removed_words = 0
    cleaned_pages: List[Dict[str, Any]] = []

    for page_idx, (page, lines, b) in enumerate(zip(pages, page_lines, page_boundaries)):
        page_num = page.get("page", page.get("index", page_idx + 1))
        to_remove: Dict[int, str] = {}

        # Standalone page numbers at very first / very last non-empty line
        for idx in (b["first_idx"], b["last_idx"]):
            if idx is not None and STANDALONE_PAGE_NUM_RE.match(lines[idx].strip()):
                to_remove[idx] = "page_number"

        # Primary running header
        h1 = b["head1"]
        h1_stripped = False
        if h1 is not None and _is_hf_candidate(lines[h1]):
            if _normalize_hf_line(lines[h1]) in primary_patterns:
                to_remove[h1] = "header"
                h1_stripped = True

        # Optional secondary running header immediately following stripped primary header
        h2 = b["head2"]
        if h1_stripped and h2 is not None and h2 != b["foot1"] and _is_hf_candidate(lines[h2]):
            if _normalize_hf_line(lines[h2]) in secondary_header_patterns:
                to_remove[h2] = "header"

        # Primary running footer
        f1 = b["foot1"]
        if f1 is not None and f1 not in to_remove and _is_hf_candidate(lines[f1]):
            if _normalize_hf_line(lines[f1]) in primary_patterns:
                to_remove[f1] = "footer"

        kept_lines = []
        for idx, line in enumerate(lines):
            if idx in to_remove:
                stripped = line.strip()
                removed_words += len(re.findall(r'\w+', stripped))
                removed_lines.append({
                    "page": page_num,
                    "kind": to_remove[idx],
                    "text": stripped,
                })
            else:
                kept_lines.append(line)

        new_page = dict(page)
        new_page["markdown"] = re.sub(r'\n{3,}', '\n\n', "\n".join(kept_lines)).strip()
        cleaned_pages.append(new_page)

    report = {
        "removed_lines": removed_lines,
        "removed_lines_count": len(removed_lines),
        "removed_patterns": sorted(primary_patterns | secondary_header_patterns),
        "removed_words": removed_words,
        "total_raw_words": total_raw_words,
        "removed_word_ratio": round(removed_words / max(1, total_raw_words), 4),
    }
    return cleaned_pages, report


def strip_running_headers_footers(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned_pages, _ = strip_running_headers_footers_with_log(pages)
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


def preprocess_pages_with_report(
    pages: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    """
    Runs the deterministic preprocessing pipeline and returns
    (cleaned_pages, cleaned_source_text, report).
    """
    if not pages:
        return [], "", {
            "removed_lines": [],
            "removed_lines_count": 0,
            "removed_patterns": [],
            "removed_words": 0,
            "total_raw_words": 0,
            "removed_word_ratio": 0.0,
        }

    step1, report = strip_running_headers_footers_with_log(pages)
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
    return merged_pages, cleaned_source_text, report


def preprocess_pages(pages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    cleaned_pages, cleaned_source_text, _ = preprocess_pages_with_report(pages)
    return cleaned_pages, cleaned_source_text


def extract_pdf_outline(pdf_path: Optional[Path]) -> List[Tuple[int, str]]:
    """
    Extracts the embedded PDF outline (bookmarks) via pdftohtml XML, including
    multi-level nested <outline> elements.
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
        if res.returncode != 0:
            return []

        start = res.stdout.find("<outline>")
        end = res.stdout.rfind("</outline>")
        if start == -1 or end == -1 or end <= start:
            return []

        outline_xml = res.stdout[start:end + len("</outline>")]
        root = ET.fromstring(outline_xml)
        outline: List[Tuple[int, str]] = []

        def _walk(node: ET.Element, level: int) -> None:
            for child in node:
                if child.tag == "item":
                    title = "".join(child.itertext()).strip()
                    if title:
                        outline.append((min(level, 4), title))
                    for sub in child:
                        if sub.tag in ("item", "outline"):
                            _walk(sub, level + 1)
                elif child.tag == "outline":
                    _walk(child, level + 1)

        _walk(root, 1)
        return outline
    except Exception:
        return []


def extract_pdf_text_layer(pdf_path: Optional[Path]) -> Dict[str, Any]:
    """
    Extracts the embedded digital text layer from a PDF via Poppler's pdftotext.
    Returns has_text_layer=False for scanned/image-only PDFs.
    """
    empty = {"has_text_layer": False, "pages": [], "full_text": "", "total_words": 0}
    if not pdf_path or not Path(pdf_path).exists():
        return empty

    try:
        res = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            return empty

        raw_pages = res.stdout.split("\x0c")
        if raw_pages and not raw_pages[-1].strip():
            raw_pages.pop()

        pages = [p.strip() for p in raw_pages]
        full_text = "\n\n".join(p for p in pages if p)
        total_words = len(re.findall(r'\w+', full_text))
        avg_words = total_words / max(1, len(pages))
        has_text_layer = total_words >= 30 and avg_words >= 10

        return {
            "has_text_layer": has_text_layer,
            "pages": pages,
            "full_text": full_text,
            "total_words": total_words,
        }
    except Exception:
        return empty


def extract_digital_pdf_as_ocr_data(pdf_path: Path) -> Optional[Dict[str, Any]]:
    """
    Builds an OCR-compatible page structure directly from a digital PDF's embedded
    text layer (via pdftotext) and outline bookmarks (via pdftohtml -xml),
    avoiding unnecessary cloud OCR for native digital PDFs.
    Returns None if the PDF lacks a sufficient text layer (e.g. scanned PDF).
    """
    layer = extract_pdf_text_layer(pdf_path)
    if not layer["has_text_layer"]:
        return None

    outline = extract_pdf_outline(pdf_path)
    outline_lookup: Dict[str, int] = {}
    for lvl, title in outline:
        key = re.sub(r'\s+', ' ', title.strip()).lower()
        if key and key not in outline_lookup:
            outline_lookup[key] = max(1, min(lvl, 4))

    # Extract embedded raster images if present
    extracted_images: List[Dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="pdfimgs_") as tmp_dir:
            res_img = subprocess.run(
                ["pdfimages", "-png", str(pdf_path), str(Path(tmp_dir) / "img")],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if res_img.returncode == 0:
                for idx, img_file in enumerate(sorted(Path(tmp_dir).glob("img-*.png"))):
                    if img_file.stat().st_size < 1500:
                        continue
                    b64 = base64.b64encode(img_file.read_bytes()).decode("ascii")
                    extracted_images.append({
                        "id": f"img-{idx}.png",
                        "image_base64": b64,
                    })
    except Exception:
        pass

    pages_out: List[Dict[str, Any]] = []
    for idx, page_text in enumerate(layer["pages"]):
        if outline_lookup:
            new_lines: List[str] = []
            for raw_line in page_text.splitlines():
                stripped = raw_line.strip()
                norm_line = re.sub(r'\s+', ' ', stripped).lower()
                if norm_line in outline_lookup:
                    lvl = outline_lookup[norm_line]
                    new_lines.append("")
                    new_lines.append(f"{'#' * lvl} {stripped}")
                    new_lines.append("")
                else:
                    new_lines.append(raw_line)
            md = re.sub(r'\n{3,}', '\n\n', "\n".join(new_lines)).strip()
        else:
            md = page_text

        pages_out.append({
            "page": idx + 1,
            "index": idx,
            "markdown": md,
            "images": extracted_images if idx == 0 else [],
        })

    return {"pages": pages_out, "source": "text_layer"}
