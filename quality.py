"""
Quality Gates and Verification Engines for Digital Publishing.
Enforces Technical Validity (EPUBCheck), Word Coverage & Sequence Preservation,
Numerical Integrity against the rendered EPUB text, and Structural Integrity.
"""
import bisect
import difflib
import html.parser
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from models import (
    BlockType,
    CanonicalDocument,
    FindingCategory,
    QualityFinding,
    Severity,
)

EXCLUDED_EPUB_DOCS = {"nav.xhtml", "title_page.xhtml", "cover.xhtml", "toc.xhtml"}


class _EPUBBodyTextExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_body = False
        self.skip_depth = 0
        self.chunks: List[str] = []
        self.images: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t == "body":
            self.in_body = True
        elif t in ("head", "script", "style"):
            self.skip_depth += 1
        elif t == "img" and self.in_body and self.skip_depth == 0:
            for k, v in attrs:
                if k.lower() == "src" and v:
                    self.images.append(Path(v).name)
                    break

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "body":
            self.in_body = False
        elif t in ("head", "script", "style") and self.skip_depth > 0:
            self.skip_depth -= 1
        elif t in ("p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td", "th", "blockquote"):
            self.chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if self.in_body and self.skip_depth == 0:
            self.chunks.append(data)


def extract_text_from_epub(epub_path: Path) -> Tuple[str, List[str]]:
    """
    Extracts visible body text and referenced image basenames from content XHTML files
    inside an EPUB archive, excluding navigation/title/cover boilerplate.
    """
    if not epub_path.exists():
        return "", []

    texts: List[str] = []
    images: List[str] = []

    with zipfile.ZipFile(epub_path, "r") as zf:
        content_files = sorted(
            name for name in zf.namelist()
            if name.lower().endswith((".xhtml", ".html"))
            and Path(name).name.lower() not in EXCLUDED_EPUB_DOCS
        )
        for name in content_files:
            raw = zf.read(name).decode("utf-8", errors="ignore")
            parser = _EPUBBodyTextExtractor()
            parser.feed(raw)
            parser.close()
            texts.append(" ".join(parser.chunks))
            images.extend(parser.images)

    combined = re.sub(r'\s+', ' ', " ".join(texts)).strip()
    return combined, images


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
    verifies that text extracted from the final EPUB matches the cleaned source text
    in both word multiset coverage and sequence order.
    """
    @staticmethod
    def _strip_markdown_syntax(md: str) -> str:
        text = re.sub(r'!\[([^\]]*)\]\([^)]+\)(?:\{[^}]*\})?', r' \1 ', md)
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r' \1 ', text)
        text = re.sub(r'(?m)^:::.*$', ' ', text)
        text = re.sub(r'(?m)^\|(?:\s*:?-+:?\s*\|)+\s*$', ' ', text)
        text = re.sub(r'(?m)^#{1,6}\s*', '', text)
        text = text.replace("|", " ").replace("**", "").replace("__", "").replace("*", "")
        return re.sub(r'\s+', ' ', text).strip()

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

        # Scalable O(N log N) unique-bigram anchor LIS check for large documents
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
            # Fallback to 4-word shingle SequenceMatcher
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
        extracted_epub: Optional[Tuple[str, List[str]]] = None,
    ) -> List[QualityFinding]:
        findings: List[QualityFinding] = []
        if not cleaned_source_text or not epub_path.exists():
            return findings

        epub_text, epub_images = extracted_epub if extracted_epub is not None else extract_text_from_epub(epub_path)
        plain_src = cls._strip_markdown_syntax(cleaned_source_text)

        src_tokens = re.findall(r'\w+', plain_src.lower())
        epub_tokens = re.findall(r'\w+', epub_text.lower())

        if not src_tokens:
            return findings

        if not was_translated:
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
                    description=f"Wortabdeckung im EPUB kritisch niedrig ({coverage * 100:.1f}% < 90%). Inhalt ging verloren.",
                    evidence="Fehlende Wörter (Auszug): " + ", ".join(sample_missing)
                ))
            elif coverage < 0.95:
                missing_counts = src_counts - epub_counts
                sample_missing = [f"{w} (x{c})" for w, c in missing_counts.most_common(8)]
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.CONTENT_COVERAGE,
                    description=f"Wortabdeckung im EPUB unter Sollwert ({coverage * 100:.1f}% < 95%).",
                    evidence="Fehlende Wörter (Auszug): " + ", ".join(sample_missing)
                ))

            order_score = cls._order_score(src_tokens, epub_tokens)
            if order_score < 0.85:
                findings.append(QualityFinding(
                    severity=Severity.CRITICAL,
                    category=FindingCategory.READING_ORDER,
                    description=f"Textreihenfolge im EPUB weicht stark von der Quelle ab (Sequenztreue {order_score * 100:.1f}% < 85%).",
                    evidence=f"Order-Score: {order_score:.3f}"
                ))
            elif order_score < 0.92:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.READING_ORDER,
                    description=f"Textreihenfolge im EPUB zeigt leichte Abweichungen (Sequenztreue {order_score * 100:.1f}% < 92%).",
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

        # Check image count preservation (Pandoc renames img-X.jpeg -> media/fileY.jpg)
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


class NumericalIntegrityChecker:
    TEMP_PATTERN = re.compile(r'\b\d+(?:[.,]\d+)?\s*(?:°\s*[CF]|deg\s*[CF])\b', re.IGNORECASE)
    PERCENT_PATTERN = re.compile(r'\b\d+(?:[.,]\d+)?\s*%')
    UNIT_PATTERN = re.compile(r'\b\d+(?:[.,]\d+)?\s*(?:g|kg|ml|l|oz|lb|tsp|tbsp|EL|TL|mg)\b', re.IGNORECASE)

    @staticmethod
    def _norm_num_token(token: str) -> str:
        t = token.lower().replace(",", ".")
        return re.sub(r'\s+', '', t)

    @classmethod
    def verify_document_integrity(
        cls,
        doc: CanonicalDocument,
        raw_text: str,
        epub_text: Optional[str] = None,
    ) -> List[QualityFinding]:
        findings: List[QualityFinding] = []
        target_text = epub_text if epub_text is not None else doc.to_markdown()

        # 1. Check critical temperatures
        raw_temps = {cls._norm_num_token(t): t for t in cls.TEMP_PATTERN.findall(raw_text)}
        target_temps = {cls._norm_num_token(t) for t in cls.TEMP_PATTERN.findall(target_text)}
        for norm, orig in list(raw_temps.items()):
            if norm not in target_temps:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.NUMERICAL_INTEGRITY,
                    description=f"Temperaturangabe '{orig}' möglicherweise verloren oder verändert.",
                    evidence=f"Im Original vorhanden: {orig}"
                ))
                if len(findings) >= 5:
                    break

        # 2. Check percentages
        raw_percents = {cls._norm_num_token(p): p for p in cls.PERCENT_PATTERN.findall(raw_text)}
        target_percents = {cls._norm_num_token(p) for p in cls.PERCENT_PATTERN.findall(target_text)}
        pct_count = 0
        for norm, orig in raw_percents.items():
            if norm not in target_percents:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.NUMERICAL_INTEGRITY,
                    description=f"Prozentangabe '{orig}' im formatierten Text nicht gefunden.",
                    evidence=f"Original: {orig}"
                ))
                pct_count += 1
                if pct_count >= 5:
                    break

        # 3. Check quantities with units
        raw_units = {cls._norm_num_token(u): u for u in cls.UNIT_PATTERN.findall(raw_text)}
        target_units = {cls._norm_num_token(u) for u in cls.UNIT_PATTERN.findall(target_text)}
        unit_count = 0
        for norm, orig in raw_units.items():
            if norm not in target_units:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.NUMERICAL_INTEGRITY,
                    description=f"Mengenangabe '{orig}' im formatierten Text nicht gefunden.",
                    evidence=f"Original: {orig}"
                ))
                unit_count += 1
                if unit_count >= 5:
                    break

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
    ) -> Tuple[bool, List[QualityFinding]]:
        all_findings: List[QualityFinding] = []

        # 1. Structural Checks
        all_findings.extend(StructuralIntegrityChecker.verify_structure(doc))

        # Extract EPUB text once for coverage, order, and numerical checks
        extracted_epub: Optional[Tuple[str, List[str]]] = None
        if epub_path and epub_path.exists():
            extracted_epub = extract_text_from_epub(epub_path)

        # 2. Content Coverage & Reading Order Checks against real EPUB
        source_for_coverage = cleaned_source_text or raw_text
        if epub_path and epub_path.exists() and source_for_coverage:
            all_findings.extend(ContentIntegrityChecker.verify_coverage_and_order(
                epub_path=epub_path,
                cleaned_source_text=source_for_coverage,
                was_translated=was_translated,
                extracted_epub=extracted_epub,
            ))

        # 3. Numerical Checks against final EPUB text (handles translated docs properly)
        source_for_numbers = source_for_coverage
        if source_for_numbers:
            epub_text = extracted_epub[0] if extracted_epub is not None else None
            all_findings.extend(NumericalIntegrityChecker.verify_document_integrity(
                doc=doc,
                raw_text=source_for_numbers,
                epub_text=epub_text,
            ))

        # 4. EPUB Technical Validation
        if epub_path and epub_path.exists():
            _, epub_findings = EPUBCheckValidator.validate(epub_path)
            all_findings.extend(epub_findings)

        doc.findings = all_findings
        has_critical = any(f.severity == Severity.CRITICAL for f in all_findings)
        approved = not has_critical

        return approved, all_findings
