"""Automatically consolidate Jupyter methodology into Word and PDF reports.

Markdown, Python implementation cells, verification outputs and executed chart
PNGs are extracted from the actual notebook version. Editing a notebook and
rerunning this script refreshes the report: no duplicated figure assets or
hand-copied methodology text to maintain.

Examples:
    python scripts/build_methodology_report.py --format both --execute
    python scripts/build_methodology_report.py --pattern '1[23]*.ipynb' --format pdf
    python scripts/build_methodology_report.py --skip-execution --exclude-code
"""

import argparse
import base64
import hashlib
import json
import textwrap
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TITLE = "Financial Time Series Research Methods and Validation"


@dataclass(frozen=True)
class ReportBlock:
    kind: str
    text: str = ""
    level: int = 0
    image: bytes | None = None


def markdown_blocks(markdown: str) -> list[ReportBlock]:
    """Convert notebook Markdown structurally rather than copying raw markup."""
    from markdown_it import MarkdownIt

    parser = MarkdownIt("commonmark")
    tokens = parser.parse(markdown)
    blocks: list[ReportBlock] = []
    current_heading = 0
    in_list = False
    for token in tokens:
        if token.type == "heading_open":
            current_heading = int(token.tag.removeprefix("h"))
        elif token.type == "heading_close":
            current_heading = 0
        elif token.type in {"bullet_list_open", "ordered_list_open"}:
            in_list = True
        elif token.type in {"bullet_list_close", "ordered_list_close"}:
            in_list = False
        elif token.type == "inline":
            pieces = []
            for child in token.children or []:
                if child.type in {"text", "code_inline", "html_inline"}:
                    pieces.append(child.content)
                elif child.type in {"softbreak", "hardbreak"}:
                    pieces.append(" ")
                elif child.type == "image":
                    pieces.append(child.content or "[image in notebook markdown]")
            content = "".join(pieces).strip()
            if content:
                kind = "heading" if current_heading else "bullet" if in_list else "paragraph"
                blocks.append(ReportBlock(kind=kind, text=content, level=current_heading))
        elif token.type in {"fence", "code_block"}:
            blocks.append(ReportBlock(kind="code", text=token.content))
    return blocks


def collect_notebook(path: Path, *, execute: bool, include_code: bool,
                     timeout: int = 240) -> list[ReportBlock]:
    """Optionally execute a Jupyter kernel and collect Markdown/outputs in order."""
    import nbformat

    notebook = nbformat.read(path, as_version=4)
    if execute:
        from nbclient import NotebookClient

        notebook = NotebookClient(
            notebook, timeout=timeout, kernel_name="python3",
            resources={"metadata": {"path": str(ROOT)}},
        ).execute()
    blocks: list[ReportBlock] = [ReportBlock("chapter", path.stem.replace("_", " "))]
    for number, cell in enumerate(notebook.cells, start=1):
        if cell.cell_type == "markdown":
            blocks.extend(markdown_blocks(cell.source))
            continue
        if cell.cell_type != "code":
            continue
        if include_code and cell.source.strip():
            blocks.append(ReportBlock("code", cell.source))
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                encoded = data["image/png"]
                if isinstance(encoded, list):
                    encoded = "".join(encoded)
                blocks.append(ReportBlock("image", text=f"Generated chart from cell {number}",
                                          image=base64.b64decode(encoded)))
            text = output.get("text") or data.get("text/plain", "")
            if isinstance(text, list):
                text = "".join(text)
            if text and "application/vnd.plotly" not in str(text) and not str(text).strip().startswith("<Figure size"):
                blocks.append(ReportBlock("output", str(text).strip()[:1400]))
    return blocks


def _add_docx_code(document, text: str, *, output: bool = False) -> None:
    from docx.oxml.ns import qn
    from docx.shared import Pt

    # Chunk by paragraphs so a long cell can break naturally across pages.
    lines = text.splitlines()
    for offset in range(0, len(lines), 20):
        block = "\n".join(lines[offset:offset + 20])
        paragraph = document.add_paragraph(style="No Spacing")
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(block)
        run.font.name = "Courier New"
        if run._element.rPr.rFonts is not None:
            run._element.rPr.rFonts.set(qn("w:ascii"), "Courier New")
            run._element.rPr.rFonts.set(qn("w:hAnsi"), "Courier New")
        run.font.size = Pt(7.3 if not output else 8.0)


def write_docx(blocks: list[ReportBlock], destination: Path, source_count: int) -> None:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = section.bottom_margin = Inches(0.75)
    section.left_margin = section.right_margin = Inches(0.82)
    for style_name in ["Title", "Subtitle", "Caption", "Heading 1", "Heading 2",
                       "Heading 3", "Heading 4"]:
        style = document.styles[style_name]
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.name = "Liberation Sans"
    title_style = document.styles["Title"]
    if title_style._element.pPr is not None:
        for node in list(title_style._element.pPr):
            if node.tag == qn("w:pBdr"):
                title_style._element.pPr.remove(node)
    title_style.font.bold = True
    document.styles["Subtitle"].font.italic = False
    document.styles["Subtitle"].font.size = Pt(11)
    document.styles["Caption"].font.size = Pt(8.5)
    document.styles["Normal"].font.name = "Liberation Sans"
    document.styles["Normal"].font.size = Pt(10)
    document.styles["Title"].font.size = Pt(23)
    document.add_paragraph(TITLE, style="Title")
    document.add_paragraph(
        f"Methods, implementation evidence and validation | {source_count} notebooks",
        style="Subtitle",
    )
    document.add_paragraph(
        "The following chapters consolidate the current methodology notebooks. "
        "Each approach is described alongside the Python implementation and "
        "validation examples. Figures are generated from the notebook code "
        "during report execution. Synthetic-data results are illustrative, "
        "not production model approval."
    )
    for block in blocks:
        if block.kind == "chapter":
            document.add_heading(block.text.title(), level=1)
        elif block.kind == "heading":
            document.add_heading(block.text, level=min(block.level + 1, 4))
        elif block.kind == "paragraph":
            document.add_paragraph(block.text)
        elif block.kind == "bullet":
            document.add_paragraph(block.text, style="List Bullet")
        elif block.kind == "code":
            _add_docx_code(document, block.text)
        elif block.kind == "output":
            _add_docx_code(document, block.text, output=True)
        elif block.kind == "image" and block.image:
            from PIL import Image as PILImage

            with PILImage.open(BytesIO(block.image)) as source:
                width, height = source.size
            scale_width = min(6.7, 6.7 * width / max(width, height * 0.6))
            document.add_picture(BytesIO(block.image), width=Inches(scale_width))
            paragraph = document.add_paragraph(block.text, style="Caption")
            paragraph.paragraph_format.space_after = Pt(9)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document.save(destination)


def write_pdf(blocks: list[ReportBlock], destination: Path, source_count: int) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        Image,
        KeepTogether,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Embedded TrueType avoids broken metric/character spacing from substitute
    # built-in Type 1 fonts in some Poppler/LibreOffice environments.
    font_dir = Path("/usr/share/fonts/truetype/dejavu")
    if (font_dir / "DejaVuSans.ttf").is_file():
        pdfmetrics.registerFont(TTFont("MethodSans", str(font_dir / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("MethodSansBold",
                                         str(font_dir / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFont(TTFont("MethodMono", str(font_dir / "DejaVuSansMono.ttf")))
        regular_font, bold_font, mono_font = "MethodSans", "MethodSansBold", "MethodMono"
    else:
        regular_font, bold_font, mono_font = "Helvetica", "Helvetica-Bold", "Courier"
    doc = SimpleDocTemplate(str(destination), pagesize=letter,
                            leftMargin=60, rightMargin=60, topMargin=54, bottomMargin=54)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"],
                              fontName=bold_font, fontSize=17, leading=23,
                              textColor=colors.black, spaceAfter=14))
    styles.add(ParagraphStyle(name="ReportBody", parent=styles["BodyText"],
                              fontName=regular_font, fontSize=9.3,
                              leading=14, spaceAfter=8))
    styles.add(ParagraphStyle(name="ReportCode", fontName=mono_font, fontSize=6.9,
                              leading=9.3, spaceBefore=3, spaceAfter=4))
    styles.add(ParagraphStyle(name="ReportOutput", fontName=mono_font, fontSize=7.3,
                              leading=9.5, textColor=colors.HexColor("#455468")))
    styles.add(ParagraphStyle(name="ReportCaption", parent=styles["BodyText"],
                              fontName=regular_font, fontSize=8,
                              textColor=colors.HexColor("#475569"),
                              spaceAfter=10))
    for style_name in ("Heading1", "Heading2", "Heading3", "Heading4"):
        styles[style_name].textColor = colors.black
        styles[style_name].fontName = bold_font
        styles[style_name].keepWithNext = True
    story = [Paragraph(escape(TITLE), styles["ReportTitle"]),
             Paragraph(f"Methods, implementation evidence and validation | {source_count} notebooks",
                       styles["ReportBody"]), Spacer(1, 8),
             Paragraph("This document consolidates methodological assumptions, Python "
                       "implementations, generated figures and validation evidence from "
                       "the current research notebooks. Synthetic results are illustrative.",
                       styles["ReportBody"])]
    for block in blocks:
        if block.kind in {"chapter", "heading"}:
            level = 1 if block.kind == "chapter" else min(block.level + 1, 4)
            story.append(Paragraph(escape(block.text.title() if block.kind == "chapter"
                                          else block.text), styles[f"Heading{level}"]))
        elif block.kind in {"paragraph", "bullet"}:
            prefix = "- " if block.kind == "bullet" else ""
            story.append(Paragraph(escape(prefix + block.text), styles["ReportBody"]))
        elif block.kind in {"code", "output"}:
            style = styles["ReportOutput"] if block.kind == "output" else styles["ReportCode"]
            wrapped = []
            for line in block.text.splitlines():
                wrapped.extend(textwrap.wrap(line.expandtabs(4), width=90,
                                              subsequent_indent="    ",
                                              replace_whitespace=False,
                                              break_long_words=True) or [""])
            for start in range(0, len(wrapped), 30):
                story.append(Preformatted("\n".join(wrapped[start:start + 30]), style))
        elif block.kind == "image" and block.image:
            reader = ImageReader(BytesIO(block.image))
            width, height = reader.getSize()
            scale = min(490 / width, 360 / height)
            figure = Image(BytesIO(block.image), width=width * scale, height=height * scale)
            story.append(KeepTogether([
                figure, Spacer(1, 4),
                Paragraph(escape(block.text), styles["ReportCaption"]),
            ]))
    doc.build(story)


def discover_notebooks(pattern: str, explicit: list[str] | None) -> list[Path]:
    if explicit:
        paths = [Path(p).resolve() for p in explicit]
    else:
        paths = sorted((ROOT / "notebooks").glob(pattern))
    if not paths:
        raise ValueError("No notebooks matched the supplied paths or glob")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Notebook files not found: {missing}")
    return paths


def generate_report(paths: list[Path], output_dir: Path, *, format: str = "both",
                    execute: bool = True, include_code: bool = True,
                    timeout: int = 240) -> list[Path]:
    """Generate one or both formats from one shared, automatically extracted model."""
    if format not in {"both", "docx", "pdf"}:
        raise ValueError("format must be both, docx or pdf")
    blocks = []
    for path in paths:
        print(f"Reading {'and executing ' if execute else ''}{path.name}")
        blocks.extend(collect_notebook(path, execute=execute,
                                       include_code=include_code, timeout=timeout))
    outputs = []
    if format in {"docx", "both"}:
        target = output_dir / "financial_methodologies.docx"
        write_docx(blocks, target, len(paths))
        outputs.append(target)
    if format in {"pdf", "both"}:
        target = output_dir / "financial_methodologies.pdf"
        write_pdf(blocks, target, len(paths))
        outputs.append(target)
    manifest = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "executed": execute, "include_code": include_code,
        "notebooks": [{"file": str(path.relative_to(ROOT) if path.is_relative_to(ROOT)
                                      else path),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                      for path in paths],
        "charts_embedded": sum(item.kind == "image" for item in blocks),
        "outputs": [str(path) for path in outputs],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )
    if execute and manifest["charts_embedded"] == 0:
        print("WARNING: Notebook execution produced no PNG charts to include")
    for output in outputs:
        print(f"Wrote {output}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", action="append", help="Explicit notebook; repeat to combine")
    parser.add_argument("--pattern", default="*.ipynb", help="Glob inside notebooks/")
    from stratflow.utils.paths import resolve_app_paths

    parser.add_argument("--output-dir", default=str(resolve_app_paths().reports))
    parser.add_argument("--format", choices=["both", "pdf", "docx"], default="both")
    parser.add_argument("--execute", action="store_true", help="Execute notebooks for new plots")
    parser.add_argument("--skip-execution", action="store_true",
                        help="Use saved notebook outputs only (fast offline preview)")
    parser.add_argument("--exclude-code", action="store_true",
                        help="Omit code listings; retains methodology text and figures")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if args.execute and args.skip_execution:
        parser.error("--execute and --skip-execution are mutually exclusive")
    inputs = discover_notebooks(args.pattern, args.notebook)
    generate_report(inputs, Path(args.output_dir), format=args.format,
                    execute=not args.skip_execution,
                    include_code=not args.exclude_code, timeout=args.timeout)


if __name__ == "__main__":
    main()
