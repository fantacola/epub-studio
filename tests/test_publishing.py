"""
Regression test suite for the Agentic Digital Publishing System.
Tests:
1. Canonical Document Representation & Serialization
2. Composite Illustration Handling (Page 7 regression benchmark)
3. EPUBCheck Technical Validity Gate
4. Numerical Integrity Check (Percentages, Temperatures, Units)
5. Recipe Structure Parsing
"""
import sys
import unittest
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import (
    CanonicalDocument,
    PublicationMetadata,
    Section,
    ContentBlock,
    BlockType,
    IngredientItem,
    Severity,
    FindingCategory
)
from quality import NumericalIntegrityChecker, StructuralIntegrityChecker, QualityGateEvaluator
from agents import StructuralEditorAgent, clean_translation_response

class TestPublishingSystem(unittest.TestCase):
    def setUp(self):
        self.metadata = PublicationMetadata(
            title="Regression Benchmark",
            author="Test Author",
            language="de",
            doc_type="cookbook"
        )
        self.editor = StructuralEditorAgent()

    def test_composite_illustration_handling(self):
        """Verifies that demonstration figures (Page 7) are not split into fake recipes."""
        sample_page_7 = {
            "page": 7,
            "markdown": (
                "Texture – A hydrocolloid recipe collection\n\n"
                "### \"Texture\" to be enhanced with pictures\n\n"
                "#### Foamed garlic oil\n\n"
                "200 g roasted garlic olive oil 16 g mono-/diglycerides (8%)\n\n"
                "Heat oil to 65 °C to dissolve mono-/diglycerides.\n\n"
                "#### Would this recipe collection be even better with pictures?\n\n"
                "![img-2.jpeg](img-2.jpeg)\n\n"
                "Photo by Chad Galliano\n\n"
                "A picture is worth a thousand words, and this is also true for recipes."
            )
        }
        doc = self.editor.transform_pages_to_canonical([sample_page_7], self.metadata)
        all_blocks = doc.get_all_blocks()
        
        # Verify a composite figure exists
        composite_figures = [b for b in all_blocks if b.type == BlockType.FIGURE and b.is_composite_figure]
        self.assertEqual(len(composite_figures), 1, "Page 7 should generate exactly 1 composite figure.")
        self.assertIn("img-2.jpeg", composite_figures[0].image_id)

        # Verify no agent/developer commentary leaked into the caption or subcomponents
        self.assertEqual(composite_figures[0].caption, "Photo by Chad Galliano")
        self.assertEqual(len(composite_figures[0].composite_subcomponents or []), 0)

        # Verify it didn't create duplicate recipe blocks
        recipe_blocks = [b for b in all_blocks if b.type == BlockType.RECIPE]
        self.assertEqual(len(recipe_blocks), 0, "Demonstration figure should not be counted as a standalone recipe.")

    def test_numerical_integrity_checker(self):
        """Verifies that temperatures, percentages and units are tracked."""
        doc = CanonicalDocument(metadata=self.metadata)
        sec = Section(title="Chapter", level=1)
        sec.blocks.append(ContentBlock(
            type=BlockType.PARAGRAPH,
            text="Erwärme die Lösung auf 65 °C und füge 16 g (8%) hinzu."
        ))
        doc.sections.append(sec)

        # Raw text with same numbers -> 0 findings
        raw_text_ok = "Heat to 65 °C and add 16 g (8%)."
        findings_ok = NumericalIntegrityChecker.verify_document_integrity(doc, raw_text_ok)
        self.assertEqual(len(findings_ok), 0)

        # Raw text with a dropped temperature (95 °C) -> should produce finding
        raw_text_missing = "Heat to 65 °C, then boil at 95 °C with 16 g."
        findings_missing = NumericalIntegrityChecker.verify_document_integrity(doc, raw_text_missing)
        self.assertTrue(any("95" in f.description for f in findings_missing))

    def test_structural_integrity_no_technical_captions(self):
        """Verifies that technical image filenames (img-2.jpeg) are flagged."""
        doc = CanonicalDocument(metadata=self.metadata)
        sec = Section(title="Chapter", level=1)
        sec.blocks.append(ContentBlock(
            type=BlockType.FIGURE,
            image_id="img-2.jpeg",
            caption="img-2.jpeg" # Unacceptable technical caption
        ))
        doc.sections.append(sec)

        findings = StructuralIntegrityChecker.verify_structure(doc)
        self.assertTrue(any(f.category == FindingCategory.IMAGE_CAPTION for f in findings))

    def test_recipe_ingredient_parsing(self):
        """Verifies structured ingredients in recipe parsing."""
        raw_lines = [
            "#### Panna Cotta",
            "500 g Schlagsahne",
            "80 g Zucker",
            "2 g Agar-Agar",
            "Sahne und Zucker aufkochen, Agar einrühren und 2 Minuten köcheln lassen."
        ]
        recipe_block = self.editor.parse_recipe_block(raw_lines, page_num=10)
        self.assertEqual(recipe_block.type, BlockType.RECIPE)
        self.assertEqual(recipe_block.recipe_title, "Panna Cotta")
        self.assertEqual(len(recipe_block.ingredients), 3)
        self.assertEqual(recipe_block.ingredients[0].quantity, "500 g")
        self.assertEqual(recipe_block.ingredients[0].name, "Schlagsahne")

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

if __name__ == "__main__":
    unittest.main()
