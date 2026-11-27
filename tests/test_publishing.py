"""
General-purpose regression test suite for the Digital Publishing System.
No book-specific hardcoding. Tests:
1. Lossless, sequence-preserving recipe parsing (including unitless ingredients & short steps)
2. Multi-paragraph recipe assembly across headings and paragraphs
3. Generic running header/footer removal (>30% page threshold with digit masking)
4. Cross-page paragraph merging & de-hyphenation (including German suspended hyphens)
5. Content coverage & reading-order gate on real Pandoc-built EPUBs
6. Numerical integrity verification on translated EPUB text
7. Pure Markdown serialization (zero raw HTML, proper alt texts, pipe tables)
8. Art Director CSS compilation (line-height, font_scale, accent_color)
9. OpenRouterClient budget enforcement (BudgetExceededError)
10. Translation response sanitizer (intros, fences, translator notes)
11. Real unpacked EPUB chapter rendering (VisualRenderer.render_epub_samples)
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents import StructuralEditorAgent, clean_translation_response
from models import (
    BlockType,
    CanonicalDocument,
    ContentBlock,
    DesignSpecification,
    FindingCategory,
    PublicationMetadata,
    Section,
    Severity,
)
from openrouter import BudgetExceededError, OpenRouterClient
from orchestrator import compile_book_css, sanitize_markdown_for_epub
from processor import (
    dehyphenate_text,
    merge_cross_page_paragraphs,
    preprocess_pages,
    strip_running_headers_footers,
)
from quality import (
    ContentIntegrityChecker,
    NumericalIntegrityChecker,
    QualityGateEvaluator,
    StructuralIntegrityChecker,
)
from renderer import VisualRenderer


class TestPublishingSystem(unittest.TestCase):
    def setUp(self):
        self.metadata = PublicationMetadata(
            title="Test Publication",
            author="Test Author",
            language="de",
            doc_type="cookbook",
        )
        self.editor = StructuralEditorAgent()

    def test_lossless_sequence_preserving_recipe_parser(self):
        """
        Verifies unitless ingredients ('2 Eier', 'Salz'), short instructions
        ('Alles verrühren.', 'Ruhen lassen.'), and long instructions stay
        in exact original order with zero bogus notes.
        """
        long_sentence = (
            "Anschließend den Teig portionsweise in einer heißen Pfanne mit etwas Butter "
            "von beiden Seiten goldbraun ausbacken."
        )
        raw_lines = [
            "200 g Mehl",
            "2 Eier",
            "Salz",
            "250 ml Milch",
            "Alles verrühren.",
            "Ruhen lassen.",
            long_sentence,
        ]
        blk = self.editor.parse_recipe_block(raw_lines, page_num=3, initial_title="Pfannkuchen")

        self.assertEqual(blk.type, BlockType.RECIPE)
        self.assertEqual(blk.recipe_title, "Pfannkuchen")
        self.assertEqual([i.raw_text for i in blk.ingredients], ["200 g Mehl", "2 Eier", "Salz", "250 ml Milch"])
        self.assertEqual(blk.instructions, ["Alles verrühren.", "Ruhen lassen.", long_sentence])
        self.assertIsNone(blk.recipe_notes)

        # Verify serialized markdown order
        doc = CanonicalDocument(metadata=self.metadata, sections=[Section(title="Rezepte", level=1, blocks=[blk])])
        md = doc.to_markdown()
        self.assertIn("- 2 Eier", md)
        self.assertIn("- Salz", md)
        idx_milch = md.index("- 250 ml Milch")
        idx_step1 = md.index("Alles verrühren.")
        idx_step2 = md.index("Ruhen lassen.")
        idx_step3 = md.index(long_sentence)
        self.assertTrue(idx_milch < idx_step1 < idx_step2 < idx_step3)

    def test_multi_paragraph_recipe_assembly(self):
        """Verifies a recipe split across title, ingredients, and instructions stays one unified RECIPE block."""
        pages = [{
            "page": 1,
            "markdown": (
                "### Klassische Pfannkuchen\n\n"
                "200 g Mehl\n2 Eier\nSalz\n250 ml Milch\n\n"
                "Alles glatt verrühren und 15 Minuten ruhen lassen.\n\n"
                "In einer beschichteten Pfanne goldbraun ausbacken."
            ),
        }]
        doc = self.editor.transform_pages_to_canonical(pages, self.metadata)
        recipes = [b for b in doc.get_all_blocks() if b.type == BlockType.RECIPE]
        self.assertEqual(len(recipes), 1)
        self.assertEqual(recipes[0].recipe_title, "Klassische Pfannkuchen")
        self.assertEqual(len(recipes[0].ingredients), 4)
        self.assertEqual(len(recipes[0].instructions), 2)

    def test_generic_running_header_footer_removal(self):
        """Verifies statistical removal (>30% pages with digit masking) and preservation of page 1 H1."""
        bodies = [
            "Erster Absatz über physikalische Grundlagen und Wärmeleitung.",
            "Zweiter Abschnitt behandelt Kristallisation und Abkühlung.",
            "Drittes Thema beschreibt Emulsionen und Stabilisatoren.",
            "Viertes Kapitel erklärt Viskosität und Fließgrenzen.",
            "Fünftes Beispiel zeigt präzise Temperaturführung.",
            "Sechster Abschnitt fasst die Messergebnisse zusammen.",
        ]
        pages = []
        for p in range(1, 7):
            header = "# Buchtitel" if p == 1 else "Mein Generisches Buch – Kapitelreihe"
            footer = f"Seite {p} von 6"
            pages.append({"page": p, "markdown": f"{header}\n\n{bodies[p - 1]}\n\n{footer}\n\n{p}"})

        cleaned = strip_running_headers_footers(pages)
        self.assertIn("# Buchtitel", cleaned[0]["markdown"])
        for p in range(1, 6):
            self.assertNotIn("Mein Generisches Buch", cleaned[p]["markdown"])
            self.assertNotIn("Seite", cleaned[p]["markdown"])
            self.assertIn(bodies[p], cleaned[p]["markdown"])

    def test_dehyphenation_and_cross_page_merge(self):
        """Verifies line-break de-hyphenation, suspended hyphen preservation, and cross-page paragraph merging."""
        dehy = dehyphenate_text("Eine langfristige Lösung für die Ver-\nwendung von Obst-\nund Gemüseprodukten.")
        self.assertIn("Verwendung", dehy)
        self.assertIn("Obst- und Gemüseprodukten", dehy)

        pages = [
            {"page": 1, "markdown": "Dies ist der erste Teil eines langen Satzes, der mitten im"},
            {"page": 2, "markdown": "zweiten Abschnitt auf der nächsten Seite weitergeht.\n\nEin neuer Absatz beginnt hier."},
        ]
        merged = merge_cross_page_paragraphs(pages)
        self.assertIn("mitten im zweiten Abschnitt auf der nächsten Seite weitergeht.", merged[0]["markdown"])
        self.assertEqual(merged[1]["markdown"], "Ein neuer Absatz beginnt hier.")

    def _build_test_epub(self, md_text: str, out_dir: Path, name: str = "test.epub") -> Path:
        md_file = out_dir / "doc.md"
        epub_file = out_dir / name
        md_file.write_text(sanitize_markdown_for_epub(md_text), encoding="utf-8")
        res = subprocess.run(
            [
                "pandoc",
                "--from=markdown-yaml_metadata_block-raw_html",
                "--to=epub3",
                "--toc",
                "--split-level=2",
                "--metadata=title:Test Book",
                "--metadata=author:Tester",
                "--metadata=lang:de",
                str(md_file),
                "-o", str(epub_file),
            ],
            cwd=out_dir,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Pandoc failed: {res.stderr}")
        return epub_file

    def test_coverage_and_order_gate_on_real_epub(self):
        """Verifies ContentIntegrityChecker detects missing text and reordered blocks in real EPUBs."""
        source_md = (
            "# Kapitel Eins\n\n"
            "Dies ist der erste Absatz mit vielen eindeutigen Wörtern über Backkunst und Gärung.\n\n"
            "Dies ist der zweite Absatz mit wichtigen Details zu Temperaturen und Zeiten.\n\n"
            "Dies ist der dritte Absatz am Ende des Kapitels über das Servieren."
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. Clean EPUB passes
            clean_epub = self._build_test_epub(source_md, tmp_dir, "clean.epub")
            findings_clean = ContentIntegrityChecker.verify_coverage_and_order(clean_epub, source_md)
            self.assertEqual(len(findings_clean), 0, f"Unexpected findings: {findings_clean}")

            # 2. Dropped content triggers CONTENT_COVERAGE CRITICAL
            dropped_md = "# Kapitel Eins\n\nDies ist der erste Absatz."
            dropped_epub = self._build_test_epub(dropped_md, tmp_dir, "dropped.epub")
            findings_dropped = ContentIntegrityChecker.verify_coverage_and_order(dropped_epub, source_md)
            self.assertTrue(
                any(f.category == FindingCategory.CONTENT_COVERAGE and f.severity == Severity.CRITICAL for f in findings_dropped)
            )

            # 3. Reordered blocks trigger READING_ORDER finding
            reordered_md = (
                "# Kapitel Eins\n\n"
                "Dies ist der dritte Absatz am Ende des Kapitels über das Servieren.\n\n"
                "Dies ist der zweite Absatz mit wichtigen Details zu Temperaturen und Zeiten.\n\n"
                "Dies ist der erste Absatz mit vielen eindeutigen Wörtern über Backkunst und Gärung."
            )
            reordered_epub = self._build_test_epub(reordered_md, tmp_dir, "reordered.epub")
            findings_reordered = ContentIntegrityChecker.verify_coverage_and_order(reordered_epub, source_md)
            self.assertTrue(
                any(f.category == FindingCategory.READING_ORDER for f in findings_reordered)
            )

    def test_numerical_integrity_with_translated_epub_text(self):
        """Verifies decimal comma normalization and checking against extracted translated EPUB text."""
        doc = CanonicalDocument(metadata=self.metadata)
        raw_source = "Heat solution to 65 °C and add 16 g (0.5%)."
        epub_text_ok = "Die Lösung auf 65°C erhitzen und 16 g (0,5 %) hinzufügen."
        findings_ok = NumericalIntegrityChecker.verify_document_integrity(doc, raw_source, epub_text=epub_text_ok)
        self.assertEqual(len(findings_ok), 0)

        epub_text_missing = "Die Lösung erhitzen und 16 g (0,5 %) hinzufügen."
        findings_missing = NumericalIntegrityChecker.verify_document_integrity(doc, raw_source, epub_text=epub_text_missing)
        self.assertTrue(any("65" in f.description for f in findings_missing))

    def test_pure_markdown_no_raw_html_and_alt_text(self):
        """Verifies CanonicalDocument.to_markdown() emits pure Pandoc Markdown with alt attributes."""
        sec = Section(title="Kapitel", level=1)
        sec.blocks.append(ContentBlock(
            type=BlockType.TABLE,
            table_headers=["Stoff", "Menge"],
            table_rows=[["Mehl | Type 405", "200 g"]],
        ))
        sec.blocks.append(ContentBlock(
            type=BlockType.FIGURE,
            image_id="img-1.jpeg",
            caption="img-1.jpeg",
            alt_text="img-1.jpeg",
        ))
        doc = CanonicalDocument(metadata=self.metadata, sections=[sec])
        md = doc.to_markdown()
        self.assertNotIn("<table", md)
        self.assertNotIn("<div", md)
        self.assertNotIn("<small", md)
        self.assertIn(r"Mehl \| Type 405", md)
        self.assertIn('![](img-1.jpeg){alt="Illustration"}', md)

        # Also check StructuralIntegrityChecker flags technical caption on block
        findings = StructuralIntegrityChecker.verify_structure(doc)
        self.assertTrue(any(f.category == FindingCategory.IMAGE_CAPTION for f in findings))

    def test_art_director_css_compilation(self):
        """Verifies DesignSpecification values (line_height, font_scale, accent_color) compile into CSS."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_css = tmp_dir / "base.css"
            base_css.write_text("body { margin: 0; }\n", encoding="utf-8")
            out_css = tmp_dir / "book.css"
            spec = DesignSpecification(profile="general", font_scale=1.1, line_height=1.55, accent_color="#1d4ed8")
            compile_book_css(base_css, spec, out_css)
            compiled = out_css.read_text(encoding="utf-8")
            self.assertIn("line-height: 1.55;", compiled)
            self.assertIn("font-size: 1.10em;", compiled)
            self.assertIn("#1d4ed8", compiled)

    def test_budget_exceeded_enforcement(self):
        """Verifies OpenRouterClient raises BudgetExceededError when spend reaches max_budget_usd."""
        client = OpenRouterClient(api_key="sk-test-dummy-key", max_budget_usd=0.05)
        client.metrics.estimated_cost_usd = 0.06
        with self.assertRaises(BudgetExceededError):
            client.call_chat(messages=[{"role": "user", "content": "Hello"}])

    def test_clean_translation_response(self):
        """Verifies stripping of conversational intros, fences, and translator notes."""
        raw_llm_text = (
            "Here is the German translation:\n"
            "```markdown\n"
            "### Zitronen-Gelee\n"
            "- 200 ml Zitronensaft\n"
            "- 2 g Agar\n\n"
            "Saft mit Agar aufkochen.\n"
            "```\n"
            "*Anmerkung des Übersetzers: Die Temperatur wurde beibehalten.*"
        )
        cleaned = clean_translation_response(raw_llm_text)
        self.assertNotIn("Here is the German translation", cleaned)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("Anmerkung des Übersetzers", cleaned)
        self.assertIn("### Zitronen-Gelee", cleaned)
        self.assertIn("- 200 ml Zitronensaft", cleaned)

    def test_render_real_epub_samples(self):
        """Verifies VisualRenderer.render_epub_samples renders PNGs from unpacked EPUB chapters."""
        md_text = (
            "# Einführung\n\n"
            "Ein einleitender Abschnitt.\n\n"
            "# Rezepte\n\n"
            "::: {.recipe-container}\n"
            "### Tee\n\n"
            "- 250 ml Wasser\n"
            "- 2 g Teeblätter\n\n"
            "Wasser aufkochen und 3 Minuten ziehen lassen.\n"
            ":::\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            epub_file = self._build_test_epub(md_text, tmp_dir, "sample.epub")
            pngs = VisualRenderer.render_epub_samples(epub_file, tmp_dir / "rendered", max_samples=2)
            self.assertGreaterEqual(len(pngs), 1)
            for p in pngs:
                self.assertTrue(p.exists())
                self.assertGreater(p.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
