"""
EPUB and PDF Visual Renderer for E-Reader Viewports and Multimodal Review.
Renders original PDF pages and generated EPUB/XHTML pages into high-resolution images
for the Independent Visual Quality Reviewer.
"""
import os
import subprocess
import base64
from pathlib import Path
from typing import List, Optional, Tuple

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
                # pdftoppm appends -07.png or -7.png
                matches = list(output_dir.glob(f"pdf_p{page_num}-*.png"))
                if matches:
                    return matches[0]
                matches = list(output_dir.glob(f"pdf_p{page_num}.png"))
                if matches:
                    return matches[0]
        except Exception as e:
            print(f"[VisualRenderer] PDF render error: {e}")
        return None

    @staticmethod
    def render_xhtml_to_reader_pages(html_content: str, css_content: str, output_dir: Path, viewport_width_in: float = 4.5, viewport_height_in: float = 6.0) -> List[Path]:
        """
        Renders semantic HTML and CSS into E-Reader sized paginated PNGs using WeasyPrint and pdftoppm.
        Typical 6" E-Reader is roughly 4.5" x 6.0" (e.g. Kindle Paperwhite / Kobo Clara).
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        pdf_out = output_dir / "rendered_reader.pdf"

        # Embed e-reader page geometry CSS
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

        # Run weasyprint to generate paginated PDF
        cmd_wp = [
            "weasyprint",
            str(html_file),
            str(pdf_out)
        ]
        try:
            res_wp = subprocess.run(cmd_wp, capture_output=True, text=True, timeout=60)
            if res_wp.returncode != 0 or not pdf_out.exists():
                print(f"[VisualRenderer] Weasyprint error: {res_wp.stderr}")
                return []

            # Now convert generated reader pages to PNGs
            png_prefix = output_dir / "epub_page"
            cmd_ppm = [
                "pdftoppm",
                "-png",
                "-r", "150",
                str(pdf_out),
                str(png_prefix)
            ]
            res_ppm = subprocess.run(cmd_ppm, capture_output=True, text=True, timeout=60)
            if res_ppm.returncode == 0:
                pages = sorted(list(output_dir.glob("epub_page-*.png")))
                return pages
        except Exception as e:
            print(f"[VisualRenderer] Reader render error: {e}")

        return []

    @staticmethod
    def file_to_base64(img_path: Path) -> Optional[str]:
        if not img_path.exists():
            return None
        with open(img_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
