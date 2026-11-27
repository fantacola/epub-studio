"""
EPUB and PDF Visual Renderer for E-Reader Viewports and Multimodal Review.
Renders original PDF pages and real unpacked EPUB XHTML chapters into high-resolution
images for the Independent Visual Quality Reviewer.
"""
import base64
import re
import subprocess
import zipfile
from pathlib import Path
from typing import List, Optional

EXCLUDED_XHTML = {"nav.xhtml", "title_page.xhtml", "cover.xhtml", "toc.xhtml"}


class VisualRenderer:
    @staticmethod
    def render_pdf_page(pdf_path: Path, page_num: int, output_dir: Path, dpi: int = 150) -> Optional[Path]:
        """
        Renders a specific page of a PDF as a PNG image using pdftoppm.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        out_prefix = output_dir / f"pdf_p{page_num}"

        cmd = [
            "pdftoppm",
            "-png",
            "-r", str(dpi),
            "-f", str(page_num),
            "-l", str(page_num),
            str(pdf_path),
            str(out_prefix)
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode == 0:
                matches = sorted(output_dir.glob(f"pdf_p{page_num}-*.png"))
                if matches:
                    return matches[0]
                matches = sorted(output_dir.glob(f"pdf_p{page_num}.png"))
                if matches:
                    return matches[0]
        except Exception as e:
            print(f"[VisualRenderer] PDF render error: {e}")
        return None

    @staticmethod
    def render_epub_samples(
        epub_path: Path,
        output_dir: Path,
        max_samples: int = 3,
        viewport_width_in: float = 4.5,
        viewport_height_in: float = 6.0,
    ) -> List[Path]:
        """
        Extracts the real EPUB archive and renders representative chapters
        (intro, recipe/table chapter, figure chapter) with WeasyPrint + pdftoppm
        so relative stylesheets and embedded images render identically to the EPUB.
        """
        if not epub_path.exists():
            return []

        output_dir.mkdir(parents=True, exist_ok=True)
        unpacked_dir = output_dir / "unpacked"
        unpacked_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(epub_path, "r") as zf:
                zf.extractall(unpacked_dir)
        except Exception as e:
            print(f"[VisualRenderer] EPUB extract error: {e}")
            return []

        chapters = sorted(
            p for p in unpacked_dir.rglob("*.xhtml")
            if p.name.lower() not in EXCLUDED_XHTML
        )
        if not chapters:
            return []

        # Pick diverse representative chapters
        selected: List[Path] = []
        selected_set = set()
        contents: dict = {}
        for ch in chapters:
            try:
                contents[ch] = ch.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                contents[ch] = ""

        # 1. First content chapter
        selected.append(chapters[0])
        selected_set.add(chapters[0])

        # 2. First chapter with a recipe or table
        if len(selected) < max_samples:
            for ch in chapters:
                if ch not in selected_set and ("recipe-container" in contents[ch] or "<table" in contents[ch]):
                    selected.append(ch)
                    selected_set.add(ch)
                    break

        # 3. First chapter with an embedded image
        if len(selected) < max_samples:
            for ch in chapters:
                if ch not in selected_set and "<img" in contents[ch]:
                    selected.append(ch)
                    selected_set.add(ch)
                    break

        # Fill remaining slots from middle chapters if needed
        if len(selected) < max_samples and len(chapters) > len(selected):
            mid = chapters[len(chapters) // 2]
            if mid not in selected_set:
                selected.append(mid)
                selected_set.add(mid)
            for ch in chapters:
                if len(selected) >= max_samples:
                    break
                if ch not in selected_set:
                    selected.append(ch)
                    selected_set.add(ch)

        viewport_style = (
            f"<style>\n"
            f"@page {{ size: {viewport_width_in}in {viewport_height_in}in; margin: 0.4in 0.35in; }}\n"
            f"body {{ font-size: 9.5pt; }}\n"
            f"</style>\n</head>"
        )

        rendered_pngs: List[Path] = []
        for idx, ch in enumerate(selected[:max_samples], start=1):
            html_str = contents[ch]
            if "</head>" in html_str:
                html_str = html_str.replace("</head>", viewport_style, 1)

            sample_xhtml = ch.parent / f"_render_sample_{idx}.xhtml"
            sample_xhtml.write_text(html_str, encoding="utf-8")
            pdf_out = output_dir / f"sample_{idx}.pdf"
            png_prefix = output_dir / f"epub_sample_{idx}"

            try:
                res_wp = subprocess.run(
                    ["weasyprint", str(sample_xhtml), str(pdf_out)],
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                if res_wp.returncode == 0 and pdf_out.exists():
                    res_ppm = subprocess.run(
                        ["pdftoppm", "-png", "-r", "150", "-f", "1", "-l", "1", str(pdf_out), str(png_prefix)],
                        capture_output=True,
                        text=True,
                        timeout=30
                    )
                    if res_ppm.returncode == 0:
                        matches = sorted(output_dir.glob(f"epub_sample_{idx}*.png"))
                        if matches:
                            rendered_pngs.append(matches[0])
            except Exception as e:
                print(f"[VisualRenderer] Sample render error on {ch.name}: {e}")

        return rendered_pngs

    @staticmethod
    def render_xhtml_to_reader_pages(
        html_content: str,
        css_content: str,
        output_dir: Path,
        viewport_width_in: float = 4.5,
        viewport_height_in: float = 6.0
    ) -> List[Path]:
        """
        Renders raw HTML and CSS into E-Reader sized paginated PNGs using WeasyPrint and pdftoppm.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        pdf_out = output_dir / "rendered_reader.pdf"

        page_css = f"""
        @page {{
            size: {viewport_width_in}in {viewport_height_in}in;
            margin: 0.4in 0.35in;
            @bottom-center {{
                content: counter(page);
                font-size: 8pt;
                color: #888888;
            }}
        }}
        body {{
            font-size: 9.5pt;
        }}
        """

        full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
{css_content}
{page_css}
</style>
</head>
<body>
{html_content}
</body>
</html>"""

        html_file = output_dir / "temp_render.html"
        html_file.write_text(full_html, encoding="utf-8")

        try:
            res_wp = subprocess.run(["weasyprint", str(html_file), str(pdf_out)], capture_output=True, text=True, timeout=60)
            if res_wp.returncode != 0 or not pdf_out.exists():
                print(f"[VisualRenderer] Weasyprint error: {res_wp.stderr}")
                return []

            png_prefix = output_dir / "epub_page"
            res_ppm = subprocess.run(
                ["pdftoppm", "-png", "-r", "150", str(pdf_out), str(png_prefix)],
                capture_output=True,
                text=True,
                timeout=60
            )
            if res_ppm.returncode == 0:
                return sorted(list(output_dir.glob("epub_page-*.png")))
        except Exception as e:
            print(f"[VisualRenderer] Reader render error: {e}")

        return []

    @staticmethod
    def file_to_base64(img_path: Path) -> Optional[str]:
        if not img_path.exists():
            return None
        with open(img_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
