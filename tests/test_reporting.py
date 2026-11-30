"""Reports are built from real notebook source, without manual chart copies."""

import base64
import json
from io import BytesIO
from pathlib import Path

from docx import Document
from PIL import Image
from pypdf import PdfReader

from scripts.build_methodology_report import (
    ReportBlock,
    collect_notebook,
    discover_notebooks,
    generate_report,
    markdown_blocks,
)

ROOT = Path(__file__).resolve().parents[1]


def test_markdown_is_structurally_rendered():
    elements = markdown_blocks("# Assumptions\n\n**Historical** evidence.\n\n- Test one\n- Test two")
    assert elements[0] == ReportBlock("heading", "Assumptions", level=1)
    assert elements[1].kind == "paragraph"
    assert "Historical" in elements[1].text
    assert [item.text for item in elements if item.kind == "bullet"] == [
        "Test one", "Test two",
    ]


def test_generate_word_pdf_and_manifest(tmp_path):
    study = ROOT / "notebooks/13_monitoring_validation.ipynb"
    outputs = generate_report([study], tmp_path, format="both", execute=False,
                              include_code=True)
    assert len(outputs) == 2
    document = Document(outputs[0])
    contents = "\n".join(p.text for p in document.paragraphs)
    assert "Financial Time Series" in contents
    assert "DriftMonitor" in contents
    reader = PdfReader(outputs[1])
    assert len(reader.pages) >= 1
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Population" in text or "performance" in text.lower()
    manifest = json.loads((tmp_path / "report_manifest.json").read_text())
    assert manifest["notebooks"][0]["file"] == "notebooks/13_monitoring_validation.ipynb"
    assert len(manifest["notebooks"][0]["sha256"]) == 64
    assert manifest["charts_embedded"] == 0


def test_png_output_is_collected_without_manual_graph_assets(tmp_path):
    import nbformat

    image = Image.new("RGB", (300, 150), "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    output = nbformat.v4.new_output(
        "display_data", data={"image/png": base64.b64encode(buffer.getvalue()).decode()},
    )
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell("# Test approach"),
        nbformat.v4.new_code_cell("print(123)", outputs=[output]),
    ])
    notebook_path = tmp_path / "custom.ipynb"
    nbformat.write(notebook, notebook_path)
    collected = collect_notebook(notebook_path, execute=False, include_code=True)
    assert len([entry for entry in collected if entry.kind == "image"]) == 1
    assert collect_notebook(notebook_path, execute=False, include_code=False)[-1].kind == "image"


def test_discover_notebooks_for_research_section():
    paths = discover_notebooks("1[23]*.ipynb", None)
    assert [p.name for p in paths] == [
        "12_embedding_anomaly_3d.ipynb", "13_monitoring_validation.ipynb",
    ]
