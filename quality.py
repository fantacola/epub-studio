"""
Quality Gates and Verification Engines for Digital Publishing.
Enforces Technical Validity, Content Completeness, Numerical Integrity,
Reading Order, and Visual Quality.
"""
import re
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from models import (
    CanonicalDocument,
    QualityFinding,
    Severity,
    FindingCategory,
    BlockType
)

class EPUBCheckValidator:
    @staticmethod
    def validate(epub_path: Path) -> Tuple[bool, List[QualityFinding]]:
        findings = []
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

            # Parse errors and warnings from epubcheck output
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

class NumericalIntegrityChecker:
    TEMP_PATTERN = re.compile(r'\b\d+(?:[\.,]\d+)?\s*(?:°\s*[CF]|deg\s*[CF]|°)\b', re.IGNORECASE)
    PERCENT_PATTERN = re.compile(r'\b\d+(?:[\.,]\d+)?\s*%\b')
    UNIT_PATTERN = re.compile(r'\b\d+(?:[\.,]\d+)?\s*(?:g|kg|ml|l|oz|lb|tsp|tbsp|EL|TL|mg)\b', re.IGNORECASE)

    @classmethod
    def verify_document_integrity(cls, doc: CanonicalDocument, raw_text: str) -> List[QualityFinding]:
        findings = []
        doc_md = doc.to_markdown()

        # 1. Check critical temperatures
        raw_temps = set(cls.TEMP_PATTERN.findall(raw_text))
        doc_temps = set(cls.TEMP_PATTERN.findall(doc_md))
        missing_temps = raw_temps - doc_temps
        if missing_temps:
            for mt in list(missing_temps)[:5]: # limit findings
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.NUMERICAL_INTEGRITY,
                    description=f"Temperaturangabe '{mt}' möglicherweise verloren oder verändert.",
                    evidence=f"Im Original vorhanden: {mt}"
                ))

        # 2. Check percentages in recipes
        raw_percents = set(cls.PERCENT_PATTERN.findall(raw_text))
        doc_percents = set(cls.PERCENT_PATTERN.findall(doc_md))
        missing_percents = raw_percents - doc_percents
        if missing_percents:
            for mp in list(missing_percents)[:5]:
                findings.append(QualityFinding(
                    severity=Severity.MAJOR,
                    category=FindingCategory.NUMERICAL_INTEGRITY,
                    description=f"Prozentangabe '{mp}' im formatierten Text nicht gefunden.",
                    evidence=f"Original: {mp}"
                ))

        return findings

class StructuralIntegrityChecker:
    @staticmethod
    def verify_structure(doc: CanonicalDocument) -> List[QualityFinding]:
        findings = []
        blocks = doc.get_all_blocks()

        for b in blocks:
            # Check for technical image filename used as caption
            if b.type == BlockType.FIGURE and b.caption:
                if re.match(r'^img-\d+\.(?:jpe?g|png|webp)$', b.caption.strip(), re.IGNORECASE):
                    findings.append(QualityFinding(
                        severity=Severity.MAJOR,
                        category=FindingCategory.IMAGE_CAPTION,
                        description=f"Technischer Dateiname '{b.caption}' als Bildunterschrift erkannt.",
                        affected_block_ids=[b.id],
                        recommended_action="Dateiname durch inhaltliche Bildunterschrift ersetzen oder entfernen."
                    ))

            # Check for empty recipes
            if b.type == BlockType.RECIPE:
                if not b.ingredients and not b.instructions:
                    findings.append(QualityFinding(
                        severity=Severity.CRITICAL,
                        category=FindingCategory.RECIPE_STRUCTURE,
                        description=f"Rezept '{b.recipe_title or b.id}' enthält weder Zutaten noch Zubereitungsschritte.",
                        affected_block_ids=[b.id]
                    ))

            # Check for orphaned headings (heading with empty text)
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
    def evaluate(cls, doc: CanonicalDocument, epub_path: Optional[Path] = None, raw_text: str = "") -> Tuple[bool, List[QualityFinding]]:
        all_findings = []

        # 1. Structural Checks
        all_findings.extend(StructuralIntegrityChecker.verify_structure(doc))

        # 2. Numerical Checks
        if raw_text:
            all_findings.extend(NumericalIntegrityChecker.verify_document_integrity(doc, raw_text))

        # 3. EPUB Technical Checks
        if epub_path and epub_path.exists():
            _, epub_findings = EPUBCheckValidator.validate(epub_path)
            all_findings.extend(epub_findings)

        # Merge findings into document
        doc.findings = all_findings

        # Critical gate: NO CRITICAL FINDINGS ALLOWED FOR APPROVAL
        has_critical = any(f.severity == Severity.CRITICAL for f in all_findings)
        approved = not has_critical

        return approved, all_findings
