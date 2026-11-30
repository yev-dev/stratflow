"""Reproducible Excel investigation workbook for a persisted construction run.

Requires the cross-platform `xlsxwriter` package (regular project dependency).
This is reporting only: no market series is exposed to any LLM.
"""
from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from stratflow.services.construction_workflow import ConstructionWorkflowService


def export_construction_excel(service: "ConstructionWorkflowService", run_id: str,
                              *, max_rows: int = 20000) -> bytes:
    """Return Excel bytes (summary, quality, scored timestamps, lineage, audit, repair)."""
    import xlsxwriter

    run = service.get(run_id)
    out = BytesIO()
    book = xlsxwriter.Workbook(out, {"in_memory": True,
                                    "strings_to_formulas": False,
                                    "strings_to_urls": False})
    title = book.add_format({"bold": True, "font_size": 16, "font_color": "#17365D"})
    header = book.add_format({"bold": True, "bg_color": "#17365D", "font_color": "#FFFFFF",
                              "text_wrap": True, "valign": "vcenter"})
    percent = book.add_format({"num_format": "0.00%"})
    number = book.add_format({"num_format": "#,##0.000000"})
    integer = book.add_format({"num_format": "#,##0"})

    def sheet(name, headings, rows, *, widths=None):
        ws = book.add_worksheet(name)
        ws.freeze_panes(2, 0)
        ws.write(0, 0, name.replace("_", " "), title)
        for j, value in enumerate(headings):
            ws.write(1, j, value, header)
            ws.set_column(j, j, (widths or {}).get(j, min(28, max(14, len(value) + 3))))
        for i, row in enumerate(rows, 2):
            for j, val in enumerate(row):
                if val is None or (isinstance(val, float) and pd.isna(val)):
                    continue
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    ws.write_number(i, j, float(val), integer if isinstance(val, int) else number)
                else:
                    ws.write_string(i, j, str(val)[:1000])
        if rows:
            ws.autofilter(1, 0, 1 + len(rows), len(headings) - 1)
        return ws

    state = run["state"]
    sheet("Overview", ["Property", "Value"], [
        ("Run ID", run_id), ("Asset", run["asset"]), ("Status", run["stage"]),
        ("Detector", state.get("anomaly_method")),
        ("Recommended vendor", state.get("recommended_source")),
        ("Approved vendor priority", ", ".join(state.get("selected_sources", []))),
        ("Gap filler", state.get("gap_method")),
        ("Unknown missing values", "Accuracy on genuinely missing prices cannot be measured"),
        ("Source aggregation", "Priority first-non-null; never average vendor quotes"),
        ("Data sharing", "Raw price observations are not sent to LLMs"),
    ], widths={0: 33, 1: 80})
    quality_headers = ["Source", "Observations", "Valid", "Missing", "Missing rate",
                       "Flat return rate", "Anomalies", "Anomaly rate", "QA status", "Rank score"]
    quality_rows = []
    for item in run["candidates"]:
        q = item["quality"]
        quality_rows.append((item["source"], q["observations"], q["valid"], q["missing"],
                             q["missing_rate"], q["flat_return_rate"], q["anomalies"],
                             q["anomaly_rate"], q["anomaly_status"], q["quality_score"]))
    ws = sheet("Vendor_Quality", quality_headers, quality_rows, widths={0: 24, 8: 37})
    for row_num in range(2, 2 + len(quality_rows)):
        ws.write_formula(row_num, 4, f"=IFERROR(D{row_num+1}/B{row_num+1},0)",
                         percent, quality_rows[row_num - 2][4])
        ws.write_number(row_num, 5, quality_rows[row_num - 2][5], percent)
        if quality_rows[row_num - 2][7] is not None:
            ws.write_number(row_num, 7, quality_rows[row_num - 2][7], percent)
        ws.set_row(row_num, 19)
    ws.set_column(5, 5, 17, percent)
    ws.set_column(7, 7, 17, percent)

    scores_rows = []
    for item in run["candidates"]:
        if not item["score_series_id"]:
            continue
        scored = service.store.select_series(item["score_series_id"])
        for ts, value in scored.iloc[:max_rows].items():
            scores_rows.append((item["source"], str(ts),
                                float(value) if pd.notna(value) else None))
    sheet("Anomaly_Scores", ["Source", "Timestamp UTC", "Detector score"],
          scores_rows[:max_rows], widths={0: 24, 1: 30, 2: 20})

    lineage = service.store.get_construction_lineage(run_id)
    sheet("Source_Lineage", ["Timestamp UTC", "Source chosen"],
          [(item["timestamp"], item["source"]) for item in lineage[:max_rows]],
          widths={0: 32, 1: 24})

    if "proposed_series_id" in state:
        comparison = service.compare(run_id)
        rows = []
        for ts, row in comparison.iloc[:max_rows].iterrows():
            rows.append((str(ts),
                         float(row["source_selected"]) if pd.notna(row["source_selected"]) else None,
                         float(row["proposed"]) if pd.notna(row["proposed"]) else None,
                         float(row["difference"]) if pd.notna(row["difference"]) else None,
                         bool(row["was_missing"])))
        compare_ws = sheet("Before_After", ["Timestamp UTC", "Selected original",
                                                 "Repaired candidate", "Difference", "Imputed"],
                           rows, widths={0: 30, 1: 25, 2: 25, 3: 19, 4: 12})
        if len(rows) >= 3:
            chart = book.add_chart({"type": "line"})
            for column, label in [(1, "Before"), (2, "After")]:
                chart.add_series({"name": label, "categories": ["Before_After", 2, 0, len(rows)+1, 0],
                                  "values": ["Before_After", 2, column, len(rows)+1, column]})
            chart.set_title({"name": "Selected vs repaired observations"})
            chart.set_size({"width": 760, "height": 340})
            compare_ws.insert_chart("G3", chart)
        metric_rows = []
        for label, value in state.get("comparison", {}).items():
            if isinstance(value, dict):
                metric_rows.extend((label + "." + k, v) for k, v in value.items())
            else:
                metric_rows.append((label, value))
        sheet("Reconstruction_Stats", ["Metric", "Value"], metric_rows,
              widths={0: 38, 1: 30})

    audit_rows = [(e["created_at"], e["event"], e["actor"], e["from"], e["to"],
                   str(e["details"])[:400]) for e in run["events"]]
    sheet("Review_Audit", ["When UTC", "Event", "Actor", "From", "To", "Details"],
          audit_rows, widths={0: 30, 1: 35, 2: 22, 3: 25, 4: 25, 5: 60})
    book.close()
    return out.getvalue()
