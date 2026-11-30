"""Word and PDF export of LLM answers, data evidence, charts and citations."""

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt

from stratflow.visualization.market_charts import market_figure

if TYPE_CHECKING:
    from stratflow.processor.workflows import ProcessorResult


def _chart_png(chart) -> BytesIO:
    fig = market_figure(chart)
    try:
        out = BytesIO()
        fig.savefig(out, format="png", dpi=140, bbox_inches="tight")
        out.seek(0)
        return out
    finally:
        plt.close(fig)


def _market_table_rows(result) -> tuple[list[str], list[list[str]]]:
    important = (("ticker", "timestamp", "close", "volume")
                 if "close" in result.frame else
                 ("ticker", "sector", "market_cap", "trailing_pe", "total_revenue", "as_of"))
    keys = [name for name in important if name in result.frame.columns]
    values = result.records()[-35:]
    return keys, [[str(record[key]) if record.get(key) is not None else "—" for key in keys]
                  for record in values]


def _word(result: "ProcessorResult", prompt: str) -> bytes:
    from docx import Document
    from docx.shared import Inches, Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Aptos"
    style.font.size = Pt(10)
    doc.add_heading("StratFlow | Document Intelligence report", 0)
    doc.add_paragraph("Generated (UTC): " + datetime.now(UTC).strftime("%Y-%m-%d %H:%M"))
    doc.add_paragraph("Processor: " + result.processor + " | LLM: " + result.model)
    doc.add_paragraph("Tools: " + (", ".join(result.tools) or "None"))
    doc.add_heading("Question / instructions", level=1)
    doc.add_paragraph(prompt)
    doc.add_heading("Generated answer", level=1)
    for paragraph in result.answer.split("\n"):
        if paragraph.strip():
            doc.add_paragraph(paragraph.replace("**", ""))
    for chart in result.charts:
        doc.add_heading(chart.title, level=2)
        doc.add_picture(_chart_png(chart), width=Inches(6))
        doc.add_paragraph(chart.caption)
    if result.market_data:
        doc.add_heading("Market data evidence", level=1)
    for data in result.market_data:
        doc.add_paragraph(f"Source: {data.provider} | Operation: {data.action} | "
                          f"Rows: {len(data.frame)}")
        doc.add_paragraph("Tabular appendix shows the last 35 rows; any chart uses the full "
                          "retrieved numerical dataset.")
        keys, rows = _market_table_rows(data)
        if keys:
            table = doc.add_table(rows=1, cols=len(keys))
            table.style = "Light Shading Accent 1"
            for col, label in zip(table.rows[0].cells, keys):
                col.text = label.replace("_", " ")
            for values in rows:
                cells = table.add_row().cells
                for cell, value in zip(cells, values):
                    cell.text = value[:60]
        for warning in data.warnings:
            doc.add_paragraph("Warning: " + warning)
    if result.sources:
        doc.add_heading("Retrieved document references", level=1)
        for source in result.sources:
            doc.add_paragraph(f"{source.citation} ({source.document_type})")
            doc.add_paragraph(source.text[:500])
    doc.add_heading("Important limitations", level=1)
    doc.add_paragraph("LLM-generated text may be incorrect. Verify every material conclusion "
                      "against original documents and provider timestamps. Latest available "
                      "price does not mean a live executable market quote. Charts are calculated "
                      "from retrieved numeric data, not generated from the LLM's prose.")
    output = BytesIO()
    doc.save(output)
    return output.getvalue()


def _pdf(result: "ProcessorResult", prompt: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    out = BytesIO()
    document = SimpleDocTemplate(out, pagesize=(595.28, 841.89),
                                 rightMargin=42, leftMargin=42, topMargin=42,
                                 bottomMargin=42)
    styles = getSampleStyleSheet()
    contents = []

    def para(value: str, style: str = "BodyText") -> None:
        contents.append(Paragraph(escape(str(value)).replace("\n", "<br/>") , styles[style]))
        contents.append(Spacer(1, 7))

    para("StratFlow | Document Intelligence report", "Title")
    para("Generated (UTC): " + datetime.now(UTC).strftime("%Y-%m-%d %H:%M"))
    para("Processor: " + result.processor + " | LLM: " + result.model)
    para("Tools: " + (", ".join(result.tools) or "None"))
    para("Question / instructions", "Heading2")
    para(prompt)
    para("Generated answer", "Heading2")
    for line in result.answer.split("\n"):
        if line.strip():
            para(line.replace("**", ""))
    for chart in result.charts:
        para(chart.title, "Heading3")
        contents.append(Image(_chart_png(chart), width=490, height=255,
                              kind="proportional"))
        para(chart.caption)
    if result.market_data:
        para("Market data evidence", "Heading2")
    for data in result.market_data:
        para(f"Source: {data.provider} | Operation: {data.action} | "
             f"Rows: {len(data.frame)}")
        para("Table shows the last 35 rows; charts use the full retrieved dataset.")
        columns, rows = _market_table_rows(data)
        if columns:
            cell_style = styles["BodyText"]
            table_data = [[Paragraph(escape(str(column)), cell_style)
                           for column in columns]]
            table_data.extend([[Paragraph(escape(value[:36]), cell_style)
                                for value in values] for values in rows])
            table = Table(table_data, repeatRows=1, hAlign="LEFT",
                          colWidths=[511 / len(columns)] * len(columns))
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE8F4")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            contents.append(table)
        for warning in data.warnings:
            para("Warning: " + warning)
    if result.sources:
        para("Retrieved document references", "Heading2")
        for source in result.sources:
            para(f"{source.citation} ({source.document_type})")
            para(source.text[:500])
    para("Important limitations", "Heading2")
    para("Verify model conclusions against cited sources and provider timestamps. "
         "Market quotes may be delayed. Charts are constructed from numeric evidence, "
         "not model-generated calculations.")
    document.build(contents)
    return out.getvalue()


def render_answer_report(result: "ProcessorResult", prompt: str,
                         *, format: Literal["docx", "pdf"]) -> bytes:
    """Pure export: identical workflow result can produce either file format."""
    if format == "docx":
        return _word(result, prompt)
    if format == "pdf":
        return _pdf(result, prompt)
    raise ValueError("Answer report format must be docx or pdf")


def save_answer_reports(result: "ProcessorResult", prompt: str, *, destination: str | Path,
                        format: Literal["docx", "pdf", "both"] = "both") -> list[Path]:
    """Write an explicitly requested report to caller-specified output path."""
    if format not in {"docx", "pdf", "both"}:
        raise ValueError("Unknown answer report format")
    target = Path(destination).expanduser().resolve().with_suffix("")
    target.parent.mkdir(parents=True, exist_ok=True)
    extensions = ("docx", "pdf") if format == "both" else (format,)
    outputs = []
    for extension in extensions:
        path = target.with_suffix("." + extension)
        path.write_bytes(render_answer_report(result, prompt, format=extension))
        outputs.append(path)
    return outputs
