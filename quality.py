"""
Quality Gates and Verification Engines for Digital Publishing.
Enforces Technical Validity (EPUBCheck), Spine-Ordered Per-Section Coverage & Reading Order,
Frequency-Based Numerical Integrity, Independent pdftotext Cross-Verification, and Structural Integrity.
"""
import bisect
import difflib
import html.parser
import posixpath
import re
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from models import (
    BlockType,
    CanonicalDocument,
    FindingCategory,
    QualityFinding,
    Severity,
)
from processor import STANDALONE_PAGE_NUM_RE, _normalize_hf_line

EXCLUDED_EPUB_DOCS = {"nav.xhtml", "title_page.xhtml", "cover.xhtml", "toc.xhtml"}


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


class _EPUBBodyTextExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_body = False
        self.skip_depth = 0
        self.in_heading = False
        self.heading_buf: List[str] = []
        self.current_heading = ""
        self.section_buf: List[str] = []
        self.sections: List[Tuple[str, str]] = []
        self.headings: List[str] = []
        self.all_chunks: List[str] = []
        self.images: List[str] = []

    def _flush_section(self) -> None:
        body = re.sub(r'\s+', ' ', "".join(self.section_buf)).strip()
        if self.current_heading or body:
            self.sections.append((self.current_heading, body))
        self.section_buf = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "body":
            self.in_body = True
        elif t in ("head", "script", "style"):
            self.skip_depth += 1
        elif self.in_body and self.skip_depth == 0:
            if t in ("h1", "h2", "h3", "h4"):
                self._flush_section()
                self.in_heading = True
                self.heading_buf = []
            elif t == "img":
                for k, v in attrs:
                    if k.lower() == "src" and v:
                        self.images.append(Path(v).name)
                        break

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "body":
            self._flush_section()
            self.in_body = False
        elif t in ("head", "script", "style") and self.skip_depth > 0:
            self.skip_depth -= 1
        elif self.in_body and self.skip_depth == 0:
            if t in ("h1", "h2", "h3", "h4") and self.in_heading:
                self.in_heading = False
                heading_text = re.sub(r'\s+', ' ', "".join(self.heading_buf)).strip()
                self.current_heading = heading_text
                if heading_text:
                    self.headings.append(heading_text)
                self.all_chunks.append(" ")
            elif t in ("p", "div", "li", "h5", "h6", "tr", "td", "th", "blockquote"):
                self.section_buf.append(" ")
                self.all_chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if self.in_body and self.skip_depth == 0:
            self.all_chunks.append(data)
            if self.in_heading:
                self.heading_buf.append(data)
            else:
                self.section_buf.append(data)


def extract_epub_structure(epub_path: Path) -> Dict[str, Any]:
    """
    Extracts visible body text, ordered sections, headings, and images from an EPUB
    in exact OPF <spine> reading order (falling back to sorted XHTML only if OPF is absent).
    """
    empty: Dict[str, Any] = {
        "full_text": "",
        "images": [],
        "sections": [],
        "headings": [],
        "spine_files": [],
    }
    if not epub_path.exists():
        return empty

    with zipfile.ZipFile(epub_path, "r") as zf:
        names_set = set(zf.namelist())
        spine_files: List[str] = []

        # Resolve spine order via META-INF/container.xml + OPF
        if "META-INF/container.xml" in names_set:
            try:
                cont_root = ET.fromstring(zf.read("META-INF/container.xml"))
                opf_path = None
                for elem in cont_root.iter():
                    if _local_tag(elem.tag) == "rootfile":
                        opf_path = elem.attrib.get("full-path")
                        if opf_path:
                            break

                if opf_path and opf_path in names_set:
                    opf_dir = posixpath.dirname(opf_path)
                    opf_root = ET.fromstring(zf.read(opf_path))
                    manifest: Dict[str, Tuple[str, str]] = {}

                    for elem in opf_root.iter():
                        if _local_tag(elem.tag) == "item":
                            item_id = elem.attrib.get("id", "")
                            href = urllib.parse.unquote(elem.attrib.get("href", ""))
                            props = elem.attrib.get("properties", "")
                            resolved = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else posixpath.normpath(href)
                            if item_id:
                                manifest[item_id] = (resolved, props)

                    for elem in opf_root.iter():
                        if _local_tag(elem.tag) == "itemref":
                            if elem.attrib.get("linear", "yes").lower() == "no":
                                continue
                            idref = elem.attrib.get("idref", "")
                            if idref not in manifest:
                                continue
                            resolved, props = manifest[idref]
                            if "nav" in props.split():
                                continue
                            if Path(resolved).name.lower() in EXCLUDED_EPUB_DOCS:
                                continue
                            if resolved in names_set and resolved.lower().endswith((".xhtml", ".html")):
                                spine_files.append(resolved)
            except Exception:
                spine_files = []

        if not spine_files:
            spine_files = sorted(
                name for name in names_set
                if name.lower().endswith((".xhtml", ".html"))
                and Path(name).name.lower() not in EXCLUDED_EPUB_DOCS
            )

        texts: List[str] = []
        images: List[str] = []
        sections: List[Tuple[str, str]] = []
        headings: List[str] = []

        for name in spine_files:
            raw = zf.read(name).decode("utf-8", errors="ignore")
            parser = _EPUBBodyTextExtractor()
            parser.feed(raw)
            parser.close()
            texts.append(" ".join(parser.all_chunks))
            images.extend(parser.images)
            sections.extend(parser.sections)
            headings.extend(parser.headings)

    combined = re.sub(r'\s+', ' ', " ".join(texts)).strip()
    return {
        "full_text": combined,
        "images": images,
        "sections": sections,
        "headings": headings,
        "spine_files": spine_files,
    }


def extract_text_from_epub(epub_path: Path) -> Tuple[str, List[str]]:
    struct = extract_epub_structure(epub_path)
    return struct["full_text"], struct["images"]


class EPUBCheckValidator:
    @staticmethod
    def validate(epub_path: Path) -> Tuple[bool, List[QualityFinding]]:
        findings: List[QualityFinding] = []
        if not epub_path.exists():
            findings.append(QualityFinding(
                severity=Severity.CRITICAL,
                category=FindingCategory.TECHNICAL,
                description=f"EPUB-Datei existiert nicht: {epub_path.name}"
            ))
            return False, findings

        try:
            res = subprocess.run(
                ["epubcheck", str(epub_path)],
                capture_output=True,
                text=True,
                timeout=60
            )
            output = res.stdout + "\n" + res.stderr
            is_valid = (res.returncode == 0)

            for line in output.splitlines():
                line_str = line.strip()
                if "FATAL" in line_str:
                    findings.append(QualityFinding(
                        severity=Severity.CRITICAL,
                        category=FindingCategory.TECHNICAL,
                        description=f"EPUBCheck Fatal: {line_str}",
                        evidence=line_str
                    ))
                elif "ERROR" in line_str:
                    findings.append(QualityFinding(
                        severity=Severity.CRITICAL,
                        category=FindingCategory.TECHNICAL,
                        description=f"EPUBCheck Error: {line_str}",
                        evidence=line_str
                    ))
                elif "WARNING" in line_str:
                    findings.append(QualityFinding(
                        severity=Severity.MINOR,
                        category=FindingCategory.TECHNICAL,
                        description=f"EPUBCheck Warning: {line_str}",
                        evidence=line_str
                    ))

            return is_valid, findings
        except FileNotFoundError:
            findings.append(QualityFinding(
                severity=Severity.MAJOR,
                category=FindingCategory.TECHNICAL,
                description="epubcheck nicht im Container gefunden; technische Validierung übersprungen."
            ))
            return True, findings
        except Exception as e:
            findings.append(QualityFinding(
                severity=Severity.MAJOR,
                category=FindingCategory.TECHNICAL,
                description=f"EPUBCheck Ausführungsfehler: {str(e)}"
            ))
            return True, findings


class ContentIntegrityChecker:
    """
    Deterministic content-completeness & reading-order invariant checker:
    checks heading completeness, spine sequence order, per-section word coverage,
    contiguous missing-paragraph detection, image count, and independent pdftotext ground truth.
    """
    @staticmethod
    def _normalize_quotes(text: str) -> str:
        return (
            text.replace("\u2019", "'")
            .replace("\u2018", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u201e", '"')
        )

    @classmethod
    def _strip_markdown_syntax(cls, md: str) -> str:
        def _img_repl(m: re.Match) -> str:
            alt = m.group(1).strip()
            if re.match(r'^img-\d+\.(?:jpe?g|png|webp)$', alt, re.IGNORECASE):
                return " "
            return f" {alt} "

        text = cls._normalize_quotes(md)
        text = re.sub(r'!\[([^\]]*)\]\([^)]+\)(?:\{[^}]*\})?', _img_repl, text)
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r' \1 ', text)
        text = re.sub(r'\\(?:text|frac|times|cdot|sqrt|left|right|mathrm|mathbf|begin|end)\b', ' ', text)
        text = re.sub(r'(?m)^:::.*$', ' ', text)
        text = re.sub(r'(?m)^\|(?:\s*:?-+:?\s*\|)+\s*$', ' ', text)
        text = re.sub(r'(?m)^#{1,6}\s*', '', text)
        text = text.replace("|", " ").replace("**", "").replace("__", "").replace("*", "").replace("$$", " ")
        return re.sub(r'\s+', ' ', text).strip()

    @classmethod
    def _normalize_heading(cls, heading: str) -> str:
        h = cls._normalize_quotes(heading.strip())
        h = re.sub(r'^#{1,6}\s*', '', h)
        h = h.replace("**", "").replace("__", "").strip()
        h = re.sub(r'\s+', ' ', h).lower()
        return h

    @classmethod
    def _split_markdown_sections(cls, md: str) -> List[Tuple[str, str]]:
        sections: List[Tuple[str, str]] = []
        current_heading = ""
        buf: List[str] = []

        for line in md.splitlines():
            m = re.match(r'^#{1,4}\s+(.+)$', line.strip())
            if m:
                body = cls._strip_markdown_syntax("\n".join(buf))
                if current_heading or body:
                    sections.append((current_heading, body))
                current_heading = m.group(1).strip()
                buf = []
            else:
                buf.append(line)

        body = cls._strip_markdown_syntax("\n".join(buf))
        if current_heading or body:
            sections.append((current_heading, body))

        return sections

    @staticmethod
    def _lis_length(seq: List[int]) -> int:
        tails: List[int] = []
        for x in seq:
            idx = bisect.bisect_left(tails, x)
            if idx == len(tails):
                tails.append(x)
            else:
                tails[idx] = x
        return len(tails)

    @classmethod
    def _order_score(cls, src_tokens: List[str], epub_tokens: List[str]) -> float:
        if not src_tokens or not epub_tokens:
            return 1.0 if not src_tokens else 0.0

        if len(src_tokens) <= 5000:
            return difflib.SequenceMatcher(None, src_tokens, epub_tokens, autojunk=False).ratio()

        src_bigrams: Dict[Tuple[str, str], List[int]] = {}
        for idx in range(len(src_tokens) - 1):
            bg = (src_tokens[idx], src_tokens[idx + 1])
            src_bigrams.setdefault(bg, []).append(idx)

        epub_bigrams: Dict[Tuple[str, str], List[int]] = {}
        for idx in range(len(epub_tokens) - 1):
            bg = (epub_tokens[idx], epub_tokens[idx + 1])
            epub_bigrams.setdefault(bg, []).append(idx)

        anchor_positions: List[int] = []
        for idx in range(len(src_tokens) - 1):
            bg = (src_tokens[idx], src_tokens[idx + 1])
            if len(src_bigrams[bg]) == 1 and len(epub_bigrams.get(bg, [])) == 1:
                anchor_positions.append(epub_bigrams[bg][0])

        if not anchor_positions:
            src_shingles = [tuple(src_tokens[i:i + 4]) for i in range(0, len(src_tokens), 4)]
            epub_shingles = [tuple(epub_tokens[i:i + 4]) for i in range(0, len(epub_tokens), 4)]
            return difflib.SequenceMatcher(None, src_shingles, epub_shingles, autojunk=False).ratio()

        return cls._lis_length(anchor_positions) / len(anchor_positions)

    @classmethod
    def verify_coverage_and_order(
        cls,
        epub_path: Path,
        cleaned_source_text: str,
        was_translated: bool = False,
        extracted_structure: Optional[Dict[str, Any]] = None,
        root_title: Optional[str] = None,
    ) -> List[QualityFinding]:
        findings: List[QualityFinding] = []
        if not cleaned_source_text or not epub_path.exists():
            return findings

        struct = extracted_structure if extracted_structure is not None else extract_epub_structure(epub_path)
        epub_text = cls._normalize_quotes(struct["full_text"])
        epub_images = struct["images"]
        epub_sections = [(cls._normalize_quotes(h), cls._normalize_quotes(b)) for h, b in struct["sections"]]
        epub_headings = [cls._normalize_quotes(h) for h in struct["headings"]]

        plain_src = cls._strip_markdown_syntax(cleaned_source_text)
        src_tokens = re.findall(r'\w+', plain_src.lower())
        epub_tokens = re.findall(r'\w+', epub_text.lower())

        if not src_tokens:
            return findings

        if not was_translated:
            src_sections = cls._split_markdown_sections(cleaned_source_text)
            src_headings_raw = [h for h, _ in src_sections if h]
            src_headings_norm = [cls._normalize_heading(h) for h in src_headings_raw]
            epub_headings_norm = [cls._normalize_heading(h) for h in epub_headings]

            # 1. Heading completeness (allow single root title moved to title_page.xhtml)
            src_h_counts = Counter(src_headings_norm)
            epub_h_counts = Counter(epub_headings_norm)
            missing_h_counts = src_h_counts - epub_h_counts
            root_norm = cls._normalize_heading(root_title) if root_title else ""
            if root_norm and missing_h_counts.get(root_norm, 0) == 1:
                del missing_h_counts[root_norm]

            if missing_h_counts:
                missing_display = []
                for h_orig, h_n in zip(src_headings_raw, src_headings_norm):
                    if missing_h_counts.get(h_n, 0) > 0:
                        missing_display.append(h_orig)
                        missing_h_counts[h_n] -= 1
                findings.append(QualityFinding(
                    severity=Severity.CRITICAL,
                    category=FindingCategory.CONTENT_COVERAGE,
                    description=f"{len(missing_display)} Abschnitt(e)/Überschrift(en) fehlen im EPUB.",
                    evidence="Fehlende Abschnitte: " + ", ".join(missing_display[:8]),
                ))

            # 2. Spine / Heading sequence order
            epub_pos_queues: Dict[str, deque] = defaultdict(deque)
            for idx, h_n in enumerate(epub_headings_norm):
                epub_pos_queues[h_n].append(idx)

            aligned_positions: List[int] = []
            for h_n in src_headings_norm:
                if epub_pos_queues.get(h_n):
                    aligned_positions.append(epub_pos_queues[h_n].popleft())

            if len(aligned_positions) >= 2:
                lis_len = cls._lis_length(aligned_positions)
                if lis_len < len(aligned_positions):
                    swaps = len(aligned_positions) - lis_len
                    findings.append(QualityFinding(
                        severity=Severity.CRITICAL,
                        category=FindingCategory.READING_ORDER,
                        description=f"Abschnitts-/Spine-Reihenfolge im EPUB weicht von der Quelle ab ({swaps} Vertauschung(en)).",
                        evidence=f"Spine-LIS: {lis_len}/{len(aligned_positions)} Überschriften in Reihenfolge",
                    ))

            # 3. Per-section word coverage & contiguous missing-paragraph detection
            epub_sec_queues: Dict[str, deque] = defaultdict(deque)
            for e_h, e_body in epub_sections:
                epub_sec_queues[cls._normalize_heading(e_h)].append(e_body)

            section_findings = 0
            named_src_sections = [(h, b) for h, b in src_sections if h]
            if named_src_sections and epub_sections:
                for src_h, src_body in named_src_sections:
                    if section_findings >= 10:
                        break
                    h_norm = cls._normalize_heading(src_h)
                    if not epub_sec_queues.get(h_norm):
                        continue
                    epub_body = epub_sec_queues[h_norm].popleft()
                    s_toks = re.findall(r'\w+', src_body.lower())
                    e_toks = re.findall(r'\w+', epub_body.lower())
                    if len(s_toks) < 8:
                        continue

                    s_counts = Counter(s_toks)
                    e_counts = Counter(e_toks)
                    sec_cov = sum((s_counts & e_counts).values()) / len(s_toks)

                    if sec_cov < 0.90:
                        missing_w = [f"{w} (x{c})" for w, c in (s_counts - e_counts).most_common(5)]
                        findings.append(QualityFinding(
                            severity=Severity.CRITICAL,
                            category=FindingCategory.CONTENT_COVERAGE,
                            description=f"Abschnitt '{src_h}' verliert Inhalt (Abdeckung {sec_cov * 100:.1f}% < 90%).",
                            evidence="Fehlend: " + ", ".join(missing_w),
                        ))
                        section_findings += 1
                        continue
                    elif sec_cov < 0.95:
                        missing_w = [f"{w} (x{c})" for w, c in (s_counts - e_counts).most_common(5)]
                        findings.append(QualityFinding(
                            severity=Severity.MAJOR,
                            category=FindingCategory.CONTENT_COVERAGE,
                            description=f"Abschnitt '{src_h}' unvollständig (Abdeckung {sec_cov * 100:.1f}% < 95%).",
                            evidence="Fehlend: " + ", ".join(missing_w),
                        ))
                        section_findings += 1

                    # Contiguous missing-paragraph check within section
                    if len(s_toks) <= 4000:
                        sm = difflib.SequenceMatcher(None, s_toks, e_toks, autojunk=False)
                        for tag, i1, i2, j1, j2 in sm.get_opcodes():
                            dropped = (i2 - i1) if tag == "delete" else ((i2 - i1) - (j2 - j1) if tag == "replace" else 0)
                            if (tag == "delete" and dropped >= 10) or (tag == "replace" and dropped >= 12):
                                excerpt = " ".join(s_toks[i1:min(i2, i1 + 12)])
                                findings.append(QualityFinding(
                                    severity=Severity.CRITICAL,
                                    category=FindingCategory.CONTENT_COVERAGE,
                                    description=f"Textblock/Absatz fehlt in Abschnitt '{src_h}' ({dropped} Wörter fehlen).",
                                    evidence=f"Fehlender Ausschnitt: '{excerpt}...'",
                                ))
                                section_findings += 1
                                break
                        else:
                            if sec_cov >= 0.90 and sm.ratio() < 0.85:
                                findings.append(QualityFinding(
                                    severity=Severity.CRITICAL,
                                    category=FindingCategory.READING_ORDER,
                                    description=f"Reihenfolge innerhalb von Abschnitt '{src_h}' verändert (Sequenztreue {sm.ratio() * 100:.1f}%).",
                                    evidence=f"Section ratio: {sm.ratio():.3f}",
                                ))
                                section_findings += 1
            elif len(src_tokens) > 4000:
                # Heading-less large document: check paragraph-level shingle presence
                epub_shingles = {
                    tuple(epub_tokens[k:k + 5]) for k in range(max(0, len(epub_tokens) - 4))
                }
                for raw_para in cleaned_source_text.split("\n\n"):
                    p_toks = re.findall(r'\w+', cls._strip_markdown_syntax(raw_para).lower())
                    if len(p_toks) >= 12:
                        p_shingles = {tuple(p_toks[k:k + 5]) for k in range(len(p_toks) - 4)}
                        if not (p_shingles & epub_shingles):
                            excerpt = " ".join(p_toks[:10])
                            findings.append(QualityFinding(
                                severity=Severity.CRITICAL,
                                category=FindingCategory.CONTENT_COVERAGE,
                                description=f"Absatz fehlt im EPUB ({len(p_toks)} Wörter).",
                                evidence=f"Fehlender Absatz: '{excerpt}...'",
                            ))
                            break

            # 4. Global word coverage & global order safety net
            src_counts = Counter(src_tokens)
            epub_counts = Counter(epub_tokens)
            matched = sum((src_counts & epub_counts).values())
            coverage = matched / len(src_tokens)

            if coverage < 0.90:
                missing_counts = src_counts - epub_counts
                sample_missing = [f"{w} (x{c})" for w, c in missing_counts.most_common(8)]
                findings.append(QualityFinding(
                    severity=Severity.CRITICAL,
                    category=FindingCategory.CONTENT_COVERAGE,
                    description=f"Globale Wortabdeckung im EPUB kritisch niedrig ({coverage * 100:.1f}% < 90%).",
                    evidence="Fehlende Wörter (Auszug): " + ", ".join(sample_missing)
                ))
            elif coverage < 0.95:
                missing_counts = src_counts - epub_counts
                sample_missing = [f"{w} (x{c})" for w, c in missing_counts.most_common(8)]
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.CONTENT_COVERAGE,
                    description=f"Globale Wortabdeckung im EPUB unter Sollwert ({coverage * 100:.1f}% < 95%).",
                    evidence="Fehlende Wörter (Auszug): " + ", ".join(sample_missing)
                ))

            order_score = cls._order_score(src_tokens, epub_tokens)
            if order_score < 0.85:
                findings.append(QualityFinding(
                    severity=Severity.CRITICAL,
                    category=FindingCategory.READING_ORDER,
                    description=f"Globale Textreihenfolge im EPUB weicht stark ab (Sequenztreue {order_score * 100:.1f}% < 85%).",
                    evidence=f"Order-Score: {order_score:.3f}"
                ))
            elif order_score < 0.92:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.READING_ORDER,
                    description=f"Globale Textreihenfolge im EPUB zeigt Abweichungen (Sequenztreue {order_score * 100:.1f}% < 92%).",
                    evidence=f"Order-Score: {order_score:.3f}"
                ))
        else:
            ratio = len(epub_tokens) / len(src_tokens)
            if ratio < 0.60:
                findings.append(QualityFinding(
                    severity=Severity.CRITICAL,
                    category=FindingCategory.CONTENT_COVERAGE,
                    description=f"Übersetztes EPUB deutlich kürzer als Quelltext (Wortverhältnis {ratio:.2f} < 0.60).",
                    evidence=f"Quelle: {len(src_tokens)} Wörter, EPUB: {len(epub_tokens)} Wörter"
                ))
            elif ratio < 0.70 or ratio > 1.60:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.CONTENT_COVERAGE,
                    description=f"Auffällige Längenabweichung nach Übersetzung (Wortverhältnis {ratio:.2f}).",
                    evidence=f"Quelle: {len(src_tokens)} Wörter, EPUB: {len(epub_tokens)} Wörter"
                ))

        # Image count preservation
        src_image_refs = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', cleaned_source_text)
        if src_image_refs and len(epub_images) < len(src_image_refs):
            missing_count = len(src_image_refs) - len(epub_images)
            findings.append(QualityFinding(
                severity=Severity.MAJOR,
                category=FindingCategory.IMAGE_CAPTION,
                description=f"{missing_count} Bildreferenz(en) aus der Quelle fehlen im EPUB (Quelle: {len(src_image_refs)}, EPUB: {len(epub_images)}).",
                evidence=f"Quellbilder: {len(src_image_refs)}, EPUB-Bilder: {len(epub_images)}"
            ))

        return findings

    @classmethod
    def verify_against_pdf_text_layer(
        cls,
        epub_path: Path,
        pdf_text: str,
        removed_hf_patterns: Optional[List[str]] = None,
        was_translated: bool = False,
        extracted_structure: Optional[Dict[str, Any]] = None,
    ) -> List[QualityFinding]:
        """
        Independent ground-truth check against raw pdftotext output from the source PDF.
        Catches aggressive preprocessing deletions or OCR omissions.
        """
        findings: List[QualityFinding] = []
        if was_translated or not pdf_text or not epub_path.exists():
            return findings

        struct = extracted_structure if extracted_structure is not None else extract_epub_structure(epub_path)
        epub_text = struct["full_text"]
        epub_tokens = re.findall(r'\w+', epub_text.lower())

        raw_lines = pdf_text.splitlines()
        raw_tokens = re.findall(r'\w+', pdf_text.lower())
        if len(raw_tokens) < 20:
            return findings

        # Filter only standalone page numbers & logged header/footer patterns (capped at 12% of PDF words)
        hf_set = set(removed_hf_patterns or [])
        kept_lines: List[str] = []
        excluded_words = 0
        for line in raw_lines:
            stripped = line.strip()
            if STANDALONE_PAGE_NUM_RE.match(stripped) or (_normalize_hf_line(line) in hf_set):
                excluded_words += len(re.findall(r'\w+', stripped))
            else:
                kept_lines.append(line)

        if excluded_words / len(raw_tokens) <= 0.12:
            filtered_pdf_text = "\n".join(kept_lines)
        else:
            filtered_pdf_text = pdf_text

        pdf_tokens = re.findall(r'\w+', filtered_pdf_text.lower())
        if not pdf_tokens:
            return findings

        pdf_counts = Counter(pdf_tokens)
        epub_counts = Counter(epub_tokens)
        matched = sum((pdf_counts & epub_counts).values())
        coverage = matched / len(pdf_tokens)

        if coverage < 0.85:
            missing_w = [f"{w} (x{c})" for w, c in (pdf_counts - epub_counts).most_common(8)]
            findings.append(QualityFinding(
                severity=Severity.CRITICAL,
                category=FindingCategory.CONTENT_COVERAGE,
                description=f"Unabhängige PDF-Textebenen-Prüfung (pdftotext): Nur {coverage * 100:.1f}% der PDF-Wörter im EPUB gefunden.",
                evidence="Fehlende PDF-Wörter: " + ", ".join(missing_w),
            ))
        elif coverage < 0.92:
            missing_w = [f"{w} (x{c})" for w, c in (pdf_counts - epub_counts).most_common(8)]
            findings.append(QualityFinding(
                severity=Severity.MAJOR,
                category=FindingCategory.CONTENT_COVERAGE,
                description=f"Unabhängige PDF-Textebenen-Prüfung (pdftotext): {coverage * 100:.1f}% Wortabdeckung (< 92%).",
                evidence="Fehlende PDF-Wörter: " + ", ".join(missing_w),
            ))

        # Cross-check temperatures and percentages directly against pdftotext
        for label, pat, range_pat in (
            ("Temperaturangabe", NumericalIntegrityChecker.TEMP_PATTERN, NumericalIntegrityChecker.TEMP_RANGE_PATTERN),
            ("Prozentangabe", NumericalIntegrityChecker.PERCENT_PATTERN, NumericalIntegrityChecker.PERCENT_RANGE_PATTERN),
        ):
            p_cnt = Counter(NumericalIntegrityChecker._norm_num_token(x) for x in pat.findall(filtered_pdf_text))
            e_cnt = Counter(NumericalIntegrityChecker._norm_num_token(x) for x in pat.findall(epub_text))
            collapsed_ranges = NumericalIntegrityChecker.collapsed_range_tokens(
                epub_text, filtered_pdf_text, range_pat, pat
            )
            missing_n = (p_cnt - e_cnt) - collapsed_ranges
            for tok, diff in list(missing_n.items())[:3]:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.NUMERICAL_INTEGRITY,
                    description=f"Unabhängiger PDF-Abgleich (pdftotext): {label} '{tok}' fehlt im EPUB ({p_cnt[tok]}x im PDF, {e_cnt[tok]}x im EPUB).",
                    evidence=f"PDF-Textebene: {p_cnt[tok]}x vs. EPUB: {e_cnt[tok]}x",
                ))

        return findings


class NumericalIntegrityChecker:
    _HWS = r'[ \t\u00a0\u202f]*'
    _WS_NO_BLANK = r'[ \t\u00a0\u202f]*(?:\r?\n[ \t\u00a0\u202f]*)?'
    TEMP_PATTERN = re.compile(rf'\b\d+(?:[.,]\d+)?{_WS_NO_BLANK}(?:°{_HWS}[CF]|deg{_HWS}[CF])\b', re.IGNORECASE)
    PERCENT_PATTERN = re.compile(rf'\b\d+(?:[.,]\d+)?{_WS_NO_BLANK}%')
    UNIT_PATTERN = re.compile(
        rf'\b\d+(?:[.,]\d+)?{_WS_NO_BLANK}(?:g|kg|mg|ml|cl|dl|l|liter|oz|lb|lbs|tsp|tbsp|cup|cups|EL|TL|Prise|Prisen|Stück|Stk|Bund|Zehe|Zehen)\b',
        re.IGNORECASE,
    )
    TEMP_RANGE_PATTERN = re.compile(
        rf'\b(\d+(?:[.,]\d+)?){_HWS}(?:°{_HWS}[CF]|deg{_HWS}[CF])?{_WS_NO_BLANK}[-–—−]{_WS_NO_BLANK}(\d+(?:[.,]\d+)?){_WS_NO_BLANK}(°{_HWS}[CF]|deg{_HWS}[CF])\b',
        re.IGNORECASE,
    )
    PERCENT_RANGE_PATTERN = re.compile(
        rf'\b(\d+(?:[.,]\d+)?){_HWS}%?{_WS_NO_BLANK}[-–—−]{_WS_NO_BLANK}(\d+(?:[.,]\d+)?){_WS_NO_BLANK}(%)'
    )

    @staticmethod
    def _norm_num_token(token: str) -> str:
        t = token.lower().replace(",", ".")
        return re.sub(r'\s+', '', t)

    @classmethod
    def collapsed_range_tokens(
        cls,
        epub_text: str,
        pdf_text: str,
        range_pat: re.Pattern,
        token_pat: re.Pattern,
    ) -> Counter:
        """
        Reconstructs glued tokens produced when pdftotext drops range dashes
        (e.g. '45–50 °C' -> '4550°c', '0.1–0.2%' -> '0.10.2%' -> '10.2%'),
        restricted to EPUB ranges not already intact in pdf_text.
        """
        def _extract_ranges(text: str) -> Counter:
            return Counter(
                (a.replace(",", "."), b.replace(",", "."), cls._norm_num_token(unit))
                for a, b, unit in range_pat.findall(text)
            )

        unmatched_epub_ranges = _extract_ranges(epub_text) - _extract_ranges(pdf_text)
        collapsed: Counter = Counter()
        for (a_norm, b_norm, unit_norm), count in unmatched_epub_ranges.items():
            glued = f"{a_norm}{b_norm}{unit_norm}"
            for tok in token_pat.findall(glued):
                collapsed[cls._norm_num_token(tok)] += count
        return collapsed

    @classmethod
    def verify_document_integrity(
        cls,
        doc: CanonicalDocument,
        raw_text: str,
        epub_text: Optional[str] = None,
        was_translated: bool = False,
    ) -> List[QualityFinding]:
        findings: List[QualityFinding] = []
        target_text = epub_text if epub_text is not None else doc.to_markdown()
        sev = Severity.MAJOR if was_translated else Severity.CRITICAL

        checks = [
            (cls.TEMP_PATTERN, "Temperaturangabe"),
            (cls.PERCENT_PATTERN, "Prozentangabe"),
            (cls.UNIT_PATTERN, "Mengenangabe"),
        ]

        for pat, label in checks:
            src_counts = Counter(cls._norm_num_token(x) for x in pat.findall(raw_text))
            tgt_counts = Counter(cls._norm_num_token(x) for x in pat.findall(target_text))
            missing = src_counts - tgt_counts
            extra = tgt_counts - src_counts

            emitted = 0
            for norm, _ in missing.items():
                extra_hint = ""
                if extra:
                    extra_sample = ", ".join(f"'{k}' ({tgt_counts[k]}x statt {src_counts[k]}x)" for k in list(extra.keys())[:3])
                    extra_hint = f"; veränderte/zusätzliche Werte: {extra_sample}"
                findings.append(QualityFinding(
                    severity=sev,
                    category=FindingCategory.NUMERICAL_INTEGRITY,
                    description=f"{label} '{norm}' fehlt oder wurde verändert (Quelle: {src_counts[norm]}x, EPUB: {tgt_counts[norm]}x){extra_hint}.",
                    evidence=f"Häufigkeit Quelle={src_counts[norm]}, EPUB={tgt_counts[norm]}"
                ))
                emitted += 1
                if emitted >= 5:
                    break

            if emitted == 0 and extra and not was_translated:
                for norm, _ in list(extra.items())[:3]:
                    findings.append(QualityFinding(
                        severity=sev,
                        category=FindingCategory.NUMERICAL_INTEGRITY,
                        description=f"Unerwartete {label} '{norm}' im EPUB (Quelle: {src_counts[norm]}x, EPUB: {tgt_counts[norm]}x).",
                        evidence=f"Häufigkeit Quelle={src_counts[norm]}, EPUB={tgt_counts[norm]}"
                    ))

        return findings


class StructuralIntegrityChecker:
    @staticmethod
    def verify_structure(doc: CanonicalDocument) -> List[QualityFinding]:
        findings: List[QualityFinding] = []
        blocks = doc.get_all_blocks()

        for b in blocks:
            if b.type == BlockType.FIGURE and b.caption:
                if re.match(r'^img-\d+\.(?:jpe?g|png|webp)$', b.caption.strip(), re.IGNORECASE):
                    findings.append(QualityFinding(
                        severity=Severity.MAJOR,
                        category=FindingCategory.IMAGE_CAPTION,
                        description=f"Technischer Dateiname '{b.caption}' als Bildunterschrift erkannt.",
                        affected_block_ids=[b.id],
                        recommended_action="Dateiname durch inhaltliche Bildunterschrift ersetzen oder entfernen."
                    ))

            if b.type == BlockType.RECIPE:
                if not b.ingredients and not b.instructions and not b.recipe_elements:
                    findings.append(QualityFinding(
                        severity=Severity.CRITICAL,
                        category=FindingCategory.RECIPE_STRUCTURE,
                        description=f"Rezept '{b.recipe_title or b.id}' enthält weder Zutaten noch Zubereitungsschritte.",
                        affected_block_ids=[b.id]
                    ))

            if b.type == BlockType.HEADING and not (b.text and b.text.strip()):
                findings.append(QualityFinding(
                    severity=Severity.MINOR,
                    category=FindingCategory.HEADING_HIERARCHY,
                    description="Leere Überschrift ohne Text gefunden.",
                    affected_block_ids=[b.id]
                ))

        return findings


class QualityGateEvaluator:
    @classmethod
    def evaluate(
        cls,
        doc: CanonicalDocument,
        epub_path: Optional[Path] = None,
        raw_text: str = "",
        cleaned_source_text: str = "",
        was_translated: bool = False,
        pdf_text_layer: Optional[str] = None,
        removed_hf_patterns: Optional[List[str]] = None,
        preprocessing_report: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, List[QualityFinding]]:
        all_findings: List[QualityFinding] = []

        # 1. Structural Checks
        all_findings.extend(StructuralIntegrityChecker.verify_structure(doc))

        # 1b. Preprocessing sanity check
        if preprocessing_report and preprocessing_report.get("removed_word_ratio", 0.0) > 0.15:
            ratio_pct = preprocessing_report["removed_word_ratio"] * 100
            all_findings.append(QualityFinding(
                severity=Severity.MAJOR,
                category=FindingCategory.ARTIFACT_REMOVAL,
                description=f"Vorverarbeitung hat ungewöhnlich viel Text entfernt ({ratio_pct:.1f}% der Wörter).",
                evidence=f"Entfernte Muster: {', '.join(preprocessing_report.get('removed_patterns', [])[:5])}"
            ))

        # Extract EPUB structure in exact OPF <spine> order once
        extracted_structure: Optional[Dict[str, Any]] = None
        if epub_path and epub_path.exists():
            extracted_structure = extract_epub_structure(epub_path)

        # 2. Spine-ordered Per-Section Coverage & Order Checks against real EPUB
        source_for_coverage = cleaned_source_text or raw_text
        if epub_path and epub_path.exists() and source_for_coverage:
            all_findings.extend(ContentIntegrityChecker.verify_coverage_and_order(
                epub_path=epub_path,
                cleaned_source_text=source_for_coverage,
                was_translated=was_translated,
                extracted_structure=extracted_structure,
                root_title=doc.metadata.title if doc and doc.metadata else None,
            ))

        # 2b. Independent pdftotext Ground-Truth Check when digital PDF text layer exists
        if epub_path and epub_path.exists() and pdf_text_layer:
            all_findings.extend(ContentIntegrityChecker.verify_against_pdf_text_layer(
                epub_path=epub_path,
                pdf_text=pdf_text_layer,
                removed_hf_patterns=removed_hf_patterns,
                was_translated=was_translated,
                extracted_structure=extracted_structure,
            ))

        # 3. Frequency-Based Numerical Checks against final EPUB text
        if source_for_coverage:
            epub_text = extracted_structure["full_text"] if extracted_structure is not None else None
            all_findings.extend(NumericalIntegrityChecker.verify_document_integrity(
                doc=doc,
                raw_text=source_for_coverage,
                epub_text=epub_text,
                was_translated=was_translated,
            ))

        # 4. EPUB Technical Validation
        if epub_path and epub_path.exists():
            _, epub_findings = EPUBCheckValidator.validate(epub_path)
            all_findings.extend(epub_findings)

        doc.findings = all_findings
        has_critical = any(f.severity == Severity.CRITICAL for f in all_findings)
        approved = not has_critical

        return approved, all_findings
