"""
General-purpose & adversarial regression test suite for the Digital Publishing System.
No book-specific hardcoding. Tests:
1. Lossless, sequence-preserving recipe parsing (including unitless ingredients & short steps)
2. Multi-paragraph recipe assembly across headings and paragraphs
3. Generic running header/footer removal & strict heading preservation (60-page stress test)
4. Cross-page paragraph merging & de-hyphenation (including German suspended hyphens)
5. Adversarial 60-recipe Quality Gate tests:
   - 1 missing recipe (~98.4% global coverage) -> CRITICAL
   - 3 missing recipes (~95.16% global coverage) -> CRITICAL
   - 1 missing paragraph inside a recipe -> CRITICAL
   - 1 changed temperature (180 -> 150 °C) with both values still elsewhere -> CRITICAL
   - 1 changed quantity (200 g -> 20 g) with both values still elsewhere -> CRITICAL
   - 2 chapters swapped in OPF <spine> -> CRITICAL
6. Real WeasyPrint-generated PDF tests:
   - 2-level nested PDF outline extraction
   - pdftotext text layer extraction & independent ground-truth gate
   - End-to-end local digital PDF -> EPUB pipeline (--split-level=1)
7. Pure Markdown serialization, contextual alt texts, Art Director CSS, Budget cap,
   Translation sanitizer, and real unpacked EPUB visual rendering.
"""
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents import StructuralEditorAgent, clean_translation_response, normalize_document_structure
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
from orchestrator import PublishingDirector, compile_book_css, sanitize_markdown_for_epub
from processor import (
    dehyphenate_text,
    extract_digital_pdf_as_ocr_data,
    extract_pdf_outline,
    extract_pdf_text_layer,
    merge_cross_page_paragraphs,
    preprocess_pages_with_report,
)
from quality import (
    ContentIntegrityChecker,
    NumericalIntegrityChecker,
    QualityGateEvaluator,
    StructuralIntegrityChecker,
    extract_epub_structure,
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

    def test_header_filter_never_strips_markdown_headings_and_logs(self):
        """
        60 pages each starting with '## Rezept Nummer N' plus a real repeating running
        header and page number: ALL 60 headings must survive, while headers/numbers are
        stripped and logged in report['removed_lines'].
        """
        pages = []
        for p in range(1, 61):
            pages.append({
                "page": p,
                "markdown": (
                    "Mein Generisches Kochbuch\n\n"
                    f"## Rezept Nummer {p}\n\n"
                    f"Einleitungstext für das {p}. Gericht mit frischen Kräutern.\n\n"
                    f"{p}"
                ),
            })

        cleaned, _, report = preprocess_pages_with_report(pages)
        for p in range(1, 61):
            md = cleaned[p - 1]["markdown"]
            self.assertIn(f"## Rezept Nummer {p}", md)
            self.assertNotIn("Mein Generisches Kochbuch", md)

        self.assertEqual(report["removed_lines_count"], 120)
        self.assertTrue(any(item["kind"] == "header" for item in report["removed_lines"]))
        self.assertTrue(any(item["kind"] == "page_number" for item in report["removed_lines"]))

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

    def _build_test_epub(self, md_text: str, out_dir: Path, name: str = "test.epub", split_level: int = 1) -> Path:
        md_file = out_dir / "doc.md"
        epub_file = out_dir / name
        md_file.write_text(sanitize_markdown_for_epub(md_text), encoding="utf-8")
        res = subprocess.run(
            [
                "pandoc",
                "--from=markdown-yaml_metadata_block-raw_html",
                "--to=epub3",
                "--toc",
                f"--split-level={split_level}",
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

    def _swap_spine_items_in_epub(self, src_epub: Path, dst_epub: Path, idx_a: int, idx_b: int) -> None:
        with zipfile.ZipFile(src_epub, "r") as zin, zipfile.ZipFile(dst_epub, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith(".opf"):
                    root = ET.fromstring(data)
                    for elem in root.iter():
                        if elem.tag.rsplit("}", 1)[-1].lower() == "spine":
                            children = list(elem)
                            # Find content chapter itemrefs (skip title/nav if present)
                            content_indices = [
                                i for i, c in enumerate(children)
                                if "ch" in c.attrib.get("idref", "")
                            ]
                            pos_a, pos_b = content_indices[idx_a], content_indices[idx_b]
                            children[pos_a], children[pos_b] = children[pos_b], children[pos_a]
                            for c in list(elem):
                                elem.remove(c)
                            for c in children:
                                elem.append(c)
                            break
                    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                zout.writestr(item, data)

    def test_adversarial_60_recipe_gate(self):
        """
        Adversarial benchmark on a 60-recipe book: verifies the sharpened Quality Gate
        catches 1 missing recipe (~98.4%), 3 missing recipes (~95.16%), 1 missing paragraph,
        1 mutated temperature (180 -> 150 °C), 1 mutated quantity (200 g -> 20 g),
        and 2 chapters swapped directly in the OPF <spine>.
        """
        recipes = []
        for i in range(1, 61):
            recipes.append(
                f"# Rezept Nummer {i}\n\n"
                f"- 200 g Mehl\n"
                f"- 20 g Butter\n"
                f"- 2 Eier\n\n"
                f"Alle Zutaten für Gericht {i} sorgfältig vermengen und bei 180 °C im vorgeheizten Ofen backen.\n\n"
                f"Danach kurz bei 150 °C fertig garen, zehn Minuten ruhen lassen und warm auf Tellern anrichten."
            )
        src_md = "\n\n".join(recipes)
        dummy_doc = CanonicalDocument(metadata=self.metadata)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clean_epub = self._build_test_epub(src_md, tmp_dir, "clean60.epub", split_level=1)
            approved, findings = QualityGateEvaluator.evaluate(
                doc=dummy_doc,
                epub_path=clean_epub,
                cleaned_source_text=src_md,
            )
            self.assertTrue(approved, f"Clean 60-recipe EPUB should pass: {findings}")
            self.assertEqual(len(findings), 0, f"Unexpected findings on clean 60-recipe EPUB: {findings}")

            # 1. 1 recipe missing (~98.4% global coverage)
            drop1_md = "\n\n".join(recipes[:29] + recipes[30:])
            drop1_epub = self._build_test_epub(drop1_md, tmp_dir, "drop1.epub")
            ok1, f1 = QualityGateEvaluator.evaluate(doc=dummy_doc, epub_path=drop1_epub, cleaned_source_text=src_md)
            self.assertFalse(ok1)
            self.assertTrue(any(f.category == FindingCategory.CONTENT_COVERAGE and f.severity == Severity.CRITICAL for f in f1))

            # 2. 3 recipes missing (~95.16% global coverage)
            drop3_md = "\n\n".join(recipes[:10] + recipes[13:])
            drop3_epub = self._build_test_epub(drop3_md, tmp_dir, "drop3.epub")
            ok3, f3 = QualityGateEvaluator.evaluate(doc=dummy_doc, epub_path=drop3_epub, cleaned_source_text=src_md)
            self.assertFalse(ok3)
            self.assertTrue(any(f.category == FindingCategory.CONTENT_COVERAGE and f.severity == Severity.CRITICAL for f in f3))

            # 3. 1 paragraph missing inside recipe 15 (heading preserved)
            mut_para = list(recipes)
            mut_para[14] = mut_para[14].rsplit("\n\n", 1)[0]
            drop_para_epub = self._build_test_epub("\n\n".join(mut_para), tmp_dir, "drop_para.epub")
            ok_p, fp = QualityGateEvaluator.evaluate(doc=dummy_doc, epub_path=drop_para_epub, cleaned_source_text=src_md)
            self.assertFalse(ok_p)
            self.assertTrue(any(f.category == FindingCategory.CONTENT_COVERAGE and f.severity == Severity.CRITICAL for f in fp))

            # 4. One temperature mutated 180 °C -> 150 °C (both values still exist in the other 59 recipes)
            mut_temp = list(recipes)
            mut_temp[5] = mut_temp[5].replace("180 °C", "150 °C", 1)
            temp_epub = self._build_test_epub("\n\n".join(mut_temp), tmp_dir, "mut_temp.epub")
            ok_t, ft = QualityGateEvaluator.evaluate(doc=dummy_doc, epub_path=temp_epub, cleaned_source_text=src_md)
            self.assertFalse(ok_t)
            self.assertTrue(any(f.category == FindingCategory.NUMERICAL_INTEGRITY and f.severity == Severity.CRITICAL for f in ft))

            # 5. One quantity mutated 200 g -> 20 g (both values still exist in the other 59 recipes)
            mut_qty = list(recipes)
            mut_qty[8] = mut_qty[8].replace("200 g", "20 g", 1)
            qty_epub = self._build_test_epub("\n\n".join(mut_qty), tmp_dir, "mut_qty.epub")
            ok_q, fq = QualityGateEvaluator.evaluate(doc=dummy_doc, epub_path=qty_epub, cleaned_source_text=src_md)
            self.assertFalse(ok_q)
            self.assertTrue(any(f.category == FindingCategory.NUMERICAL_INTEGRITY and f.severity == Severity.CRITICAL for f in fq))

            # 6. Two chapters swapped in OPF <spine> (content identical, order broken!)
            swapped_epub = tmp_dir / "swapped_spine.epub"
            self._swap_spine_items_in_epub(clean_epub, swapped_epub, 10, 20)
            ok_s, fs = QualityGateEvaluator.evaluate(doc=dummy_doc, epub_path=swapped_epub, cleaned_source_text=src_md)
            self.assertFalse(ok_s)
            self.assertTrue(any(f.category == FindingCategory.READING_ORDER and f.severity == Severity.CRITICAL for f in fs))

    def test_real_pdf_nested_outline_pdftotext_and_local_pipeline(self):
        """
        Generates a real multi-page PDF via WeasyPrint with 2-level nested bookmarks,
        verifies nested outline extraction, pdftotext verification, and full local
        digital-PDF -> EPUB3 conversion (--split-level=1).
        """
        html_src = """<!DOCTYPE html>
        <html lang="de"><head><meta charset="utf-8" /><style>
        @page { size: A5; margin: 15mm; }
        h1 { bookmark-level: 1; page-break-before: always; }
        h1.first { page-break-before: auto; }
        h2 { bookmark-level: 2; }
        </style></head><body>
        <h1 class="first">Teil Eins</h1>
        <p>Dies ist die Einführung des digitalen Kochbuchs mit ausführlichen Erklärungen zur Technik.</p>
        <h2>Kapitel 1.1</h2>
        <p>200 g Mehl<br/>2 Eier<br/>Salz<br/>Alles verrühren und bei 180 °C goldbraun backen.</p>
        <h2>Kapitel 1.2</h2>
        <p>Hier folgen weitere Grundlagen über Temperaturkontrolle und präzise Messungen bei 65 °C.</p>
        <h1>Teil Zwei</h1>
        <p>Im zweiten großen Abschnitt betrachten wir fortgeschrittene Zubereitungsmethoden.</p>
        <h2>Kapitel 2.1</h2>
        <p>500 ml Milch<br/>30 g Zucker<br/>Kurz aufkochen und drei Minuten sanft köcheln lassen.</p>
        </body></html>"""

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            html_file = tmp_dir / "book.html"
            pdf_file = tmp_dir / "book.pdf"
            html_file.write_text(html_src, encoding="utf-8")
            subprocess.run(["weasyprint", str(html_file), str(pdf_file)], check=True, capture_output=True)

            # 1. Nested outline extraction
            outline = extract_pdf_outline(pdf_file)
            self.assertEqual(
                outline,
                [
                    (1, "Teil Eins"),
                    (2, "Kapitel 1.1"),
                    (2, "Kapitel 1.2"),
                    (1, "Teil Zwei"),
                    (2, "Kapitel 2.1"),
                ],
            )

            # 2. Digital text layer extraction
            layer = extract_pdf_text_layer(pdf_file)
            self.assertTrue(layer["has_text_layer"])
            self.assertIn("Temperaturkontrolle", layer["full_text"])

            # 3. Full local pipeline via text_layer -> EPUB
            ocr_data = extract_digital_pdf_as_ocr_data(pdf_file)
            self.assertIsNotNone(ocr_data)
            out_dir = tmp_dir / "out"
            out_dir.mkdir()
            director = PublishingDirector(mode="fast")
            res = director.execute_publishing_pipeline(
                ocr_data=ocr_data,
                title="Digitales Testbuch",
                author="Autorin",
                lang="de",
                output_dir=out_dir,
                clean_stem="digital_test",
                profile="cookbook",
                profiles_dir=Path(__file__).parent.parent / "profiles",
                default_css=Path(__file__).parent.parent / "epub.css",
                pdf_path=pdf_file,
            )
            self.assertTrue(res["approved"], f"Real PDF pipeline should approve cleanly: {res['findings']}")

            # Verify --split-level=1 splits on H1 (Teil Eins & Teil Zwei) rather than every H2
            struct = extract_epub_structure(out_dir / "digital_test.epub")
            self.assertLessEqual(len(struct["spine_files"]), 3)

            # 4. Independent pdftotext gate catches truncation even if cleaned_source_text is missing a chapter
            truncated_md = "# Teil Eins\n\nDies ist die Einführung des digitalen Kochbuchs."
            trunc_epub = self._build_test_epub(truncated_md, tmp_dir, "trunc.epub")
            pdf_findings = ContentIntegrityChecker.verify_against_pdf_text_layer(
                trunc_epub, layer["full_text"]
            )
            self.assertTrue(
                any(f.category == FindingCategory.CONTENT_COVERAGE and f.severity == Severity.CRITICAL for f in pdf_findings)
            )

    def test_numerical_integrity_with_translated_epub_text(self):
        """Verifies decimal comma normalization and frequency checking against extracted translated EPUB text."""
        doc = CanonicalDocument(metadata=self.metadata)
        raw_source = "Heat solution to 65 °C and add 16 g (0.5%)."
        epub_text_ok = "Die Lösung auf 65°C erhitzen und 16 g (0,5 %) hinzufügen."
        findings_ok = NumericalIntegrityChecker.verify_document_integrity(
            doc, raw_source, epub_text=epub_text_ok, was_translated=True
        )
        self.assertEqual(len(findings_ok), 0)

        epub_text_missing = "Die Lösung erhitzen und 16 g (0,5 %) hinzufügen."
        findings_missing = NumericalIntegrityChecker.verify_document_integrity(
            doc, raw_source, epub_text=epub_text_missing, was_translated=True
        )
        self.assertTrue(any("65" in f.description for f in findings_missing))

    def test_pure_markdown_no_raw_html_and_contextual_alt_text(self):
        """Verifies CanonicalDocument.to_markdown() emits pure Pandoc Markdown and contextual alt texts."""
        pages = [{
            "page": 1,
            "markdown": "## Brotbacken\n\n![img-1.jpeg](img-1.jpeg)",
        }]
        doc = self.editor.transform_pages_to_canonical(pages, self.metadata)
        doc.sections[-1].blocks.append(ContentBlock(
            type=BlockType.TABLE,
            table_headers=["Stoff", "Menge"],
            table_rows=[["Mehl | Type 405", "200 g"]],
        ))
        md = doc.to_markdown()
        self.assertNotIn("<table", md)
        self.assertNotIn("<div", md)
        self.assertNotIn("<small", md)
        self.assertIn(r"Mehl \| Type 405", md)
        self.assertIn('![](img-1.jpeg){alt="Abbildung: Brotbacken"}', md)

        # StructuralIntegrityChecker still flags explicitly bad technical captions
        bad_doc = CanonicalDocument(
            metadata=self.metadata,
            sections=[Section(
                title="Kapitel",
                level=1,
                blocks=[ContentBlock(type=BlockType.FIGURE, image_id="img-1.jpeg", caption="img-1.jpeg")],
            )],
        )
        findings = StructuralIntegrityChecker.verify_structure(bad_doc)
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

    def test_h1_chapter_normalization_eliminates_fragmented_pages(self):
        """
        Verifies empty synthetic root removal and demotion of consecutive short front-matter H1s,
        lone-figure H1s, and single-recipe H1s to H2 while genuine chapters stay H1.
        """
        from models import IngredientItem
        doc = CanonicalDocument(
            metadata=PublicationMetadata(title="Mein Buch", author="Autor", language="de", doc_type="cookbook"),
            sections=[
                Section(title="Mein Buch", level=1, blocks=[]),
                Section(title="**Vorwort**", level=1, blocks=[
                    ContentBlock(type=BlockType.PARAGRAPH, text="Kurze Vorbemerkung zum Buch.")
                ]),
                Section(title="**Hinweis**", level=1, blocks=[
                    ContentBlock(type=BlockType.PARAGRAPH, text="Noch ein kurzer Hinweis.")
                ]),
                Section(title="Titelbild", level=1, blocks=[
                    ContentBlock(type=BlockType.FIGURE, image_id="img-0.jpeg")
                ]),
                Section(title="Hauptkapitel Suppen", level=1, blocks=[
                    ContentBlock(type=BlockType.PARAGRAPH, text=" ".join(["Suppenwissen"] * 130))
                ]),
                Section(title="Tomatensuppe", level=1, blocks=[
                    ContentBlock(
                        type=BlockType.RECIPE,
                        recipe_title="Tomatensuppe",
                        ingredients=[IngredientItem(raw_text="500 g Tomaten", name="Tomaten")],
                        instructions=["Tomaten kochen und pürieren."],
                    )
                ]),
            ],
        )
        normalize_document_structure(doc)
        titles_levels = [(s.title, s.level) for s in doc.sections]
        self.assertEqual(titles_levels[0], ("Vorwort", 1))
        self.assertEqual(titles_levels[1], ("Hinweis", 2))
        self.assertEqual(titles_levels[2], ("Titelbild", 2))
        self.assertEqual(titles_levels[3], ("Hauptkapitel Suppen", 1))
        self.assertEqual(titles_levels[4], ("Tomatensuppe", 2))

    def test_heading_group_couples_heading_with_first_element(self):
        """
        Verifies headings couple with compact paragraphs (<=420 chars) and compact ingredient
        lists (<=8 items) inside ::: {.heading-group}, while huge paragraphs are NOT trapped.
        """
        from models import IngredientItem
        long_para = " ".join(["Langtext"] * 90)
        sec = Section(
            title="Kapitel",
            level=1,
            blocks=[
                ContentBlock(type=BlockType.HEADING, level=3, text="Kurzer Abschnitt"),
                ContentBlock(type=BlockType.PARAGRAPH, text="Erster kompakter Absatz."),
                ContentBlock(type=BlockType.HEADING, level=3, text="Langer Abschnitt"),
                ContentBlock(type=BlockType.PARAGRAPH, text=long_para),
                ContentBlock(
                    type=BlockType.RECIPE,
                    recipe_title="Schnelles Dressing",
                    ingredients=[IngredientItem(raw_text="30 ml Olivenöl", name="Olivenöl")],
                    instructions=["Alles gut verquirlen."],
                ),
            ],
        )
        doc = CanonicalDocument(metadata=self.metadata, sections=[sec])
        md = doc.to_markdown()
        self.assertIn("::: {.heading-group}\n### Kurzer Abschnitt\n\nErster kompakter Absatz.\n:::", md)
        self.assertNotIn("::: {.heading-group}\n### Langer Abschnitt", md)
        self.assertIn("### Langer Abschnitt\n\n" + long_para, md)
        self.assertIn("::: {.heading-group}\n### Schnelles Dressing\n\n- 30 ml Olivenöl\n:::", md)
        self.assertIn("Alles gut verquirlen.", md)

    def test_css_prevents_lonely_graphics_and_double_page_breaks(self):
        """Verifies all CSS profiles enforce max-height: 55vh on img, orphans/widows, and no H1 page-break-before."""
        root = Path(__file__).parent.parent
        css_files = [root / "epub.css"] + sorted((root / "profiles").glob("*.css"))
        self.assertEqual(len(css_files), 6)
        for css_path in css_files:
            content = css_path.read_text(encoding="utf-8")
            self.assertIn("max-height: 55vh;", content, f"Missing max-height in {css_path.name}")
            self.assertIn("orphans: 2;", content, f"Missing orphans in {css_path.name}")
            self.assertIn("widows: 2;", content, f"Missing widows in {css_path.name}")
            self.assertNotIn("page-break-before: always;", content.split(".page-break")[0], f"Unexpected page-break-before on h1 in {css_path.name}")

    def test_pdftotext_range_reconciliation_and_no_cross_line_units(self):
        """
        Verifies pdftotext range dash dropouts (e.g. 45-50 °C -> 4550°c, 0.1-0.2% -> 10.2%)
        and cross-line unit headers (270 518\\n\\n°F °C) do not trigger false positives,
        while genuine missing numbers and unmasked collisions still fail.
        """
        filler = " ".join(["Kulinarische Grundlagen und Texturen in der modernen Küche."] * 5)
        md_text = (
            "# Kapitel 1\n\n"
            f"{filler}\n\n"
            "Abkühlen auf 45–50 °C, danach weiter erhitzen auf 145–150 °C oder halten bei 50–60 °C.\n\n"
            "Konzentration 0.24–3%, Ersatz durch 0.1–0.2% und niedrig dosiert bei 0.025–0.035%.\n\n"
            "270 518\n\n°F °C\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            epub_file = self._build_test_epub(md_text, tmp_dir, "ranges.epub")

            glued_pdf_text = (
                "Kapitel 1\n"
                f"{filler}\n"
                "Abkühlen auf 4550 °C, danach weiter erhitzen auf 145150 °C oder halten bei 5060 °C.\n"
                "Konzentration 0.243%, Ersatz durch 0.10.2% und niedrig dosiert bei 0.0250.035%.\n"
                "270 518\n\n°F °C\n"
            )
            findings = ContentIntegrityChecker.verify_against_pdf_text_layer(epub_file, glued_pdf_text)
            num_findings = [f for f in findings if f.category == FindingCategory.NUMERICAL_INTEGRITY]
            self.assertEqual(num_findings, [], f"Unexpected numerical findings: {num_findings}")

            # Negative case 1: a genuinely missing temperature must still be flagged
            missing_temp_pdf = glued_pdf_text + "\nBacken bei 180 °C für zwanzig Minuten.\n"
            findings_missing = ContentIntegrityChecker.verify_against_pdf_text_layer(epub_file, missing_temp_pdf)
            self.assertTrue(
                any(f.category == FindingCategory.NUMERICAL_INTEGRITY and "180°c" in f.description for f in findings_missing),
                f"Expected missing 180°c finding, got: {findings_missing}",
            )

            # Negative case 2: an intact range in pdf_text must NOT mask a separate missing 10.2%
            intact_range_plus_missing = (
                "Kapitel 1\n"
                f"{filler}\n"
                "Abkühlen auf 45–50 °C, danach weiter erhitzen auf 145–150 °C oder halten bei 50–60 °C.\n"
                "Konzentration 0.24–3%, Ersatz durch 0.1–0.2% und niedrig dosiert bei 0.025–0.035%.\n"
                "Zusätzlich fehlender Wert 10.2% im Text.\n"
                "270 518\n\n°F °C\n"
            )
            findings_unmasked = ContentIntegrityChecker.verify_against_pdf_text_layer(epub_file, intact_range_plus_missing)
            self.assertTrue(
                any(f.category == FindingCategory.NUMERICAL_INTEGRITY and "10.2%" in f.description for f in findings_unmasked),
                f"Expected unmasked 10.2% finding, got: {findings_unmasked}",
            )


if __name__ == "__main__":
    unittest.main()
