"""Discover Excel capabilities and run an offline Python integration smoke demo."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from shutil import copyfile
from stratflow.config import load_app_config
from .facade import StratFlowExcelService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StratFlow Python Excel integration")
    parser.add_argument("action", choices=["capabilities", "demo", "setup", "export-template"],
                        help="List supported operations, run an offline demonstration or show setup steps")
    parser.add_argument("--output", default=".", help="Destination directory for export-template")
    args = parser.parse_args(argv)
    if args.action == "export-template":
        for path in export_template(Path(args.output)):
            print(path)
        return 0
    if args.action == "setup":
        print("Install: python -m pip install -e '.[excel,notebooks]'\n"
              "Run: xlwings addin install\n"
              "Open excel/StratFlow_Excel_Starter.xlsx in desktop Excel; save as .xlsm.\n"
              "Import excel/vba/StratFlowMacros.bas, then use Developer > Macros.\n"
              "Set xlwings interpreter to start_flow Python, and enable trusted macros.")
        return 0
    service = StratFlowExcelService(load_app_config())
    if args.action == "capabilities":
        print(service.capabilities().to_string(index=False))
        return 0
    import numpy as np
    import pandas as pd
    dates = pd.bdate_range("2025-01-01", periods=160)
    rng = np.random.default_rng(13)
    levels = pd.Series(100 + rng.standard_normal(len(dates)).cumsum(), index=dates)
    levels.iloc[31] = np.nan
    levels.iloc[65:68] = np.nan
    repaired = service.gap_fill(levels)
    print(json.dumps({"input_rows": len(levels), "missing_before": int(levels.isna().sum()),
                      "missing_after": int(repaired["reconstructed"].isna().sum()),
                      "preserves_observations": bool((repaired["reconstructed"][levels.notna()]
                                                      == levels[levels.notna()]).all())}, indent=2))
    return 0




def export_template(destination: Path) -> list[Path]:
    """Export the installable workbook/VBA bridge, both from source and wheel."""
    target = Path(destination).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    local_dir = Path(__file__).resolve().parent / "assets"
    if local_dir.is_dir():
        workbook = local_dir / "StratFlow_Excel_Starter.xlsx"
        macros = local_dir / "StratFlowMacros.bas"
        readme = local_dir / "README.md"
    else:
        root = Path(__file__).resolve().parents[3] / "excel"
        workbook = root / "StratFlow_Excel_Starter.xlsx"
        macros = root / "vba" / "StratFlowMacros.bas"
        readme = root / "README.md"
    result = []
    for item in (workbook, macros, readme):
        if not item.is_file():
            raise FileNotFoundError(f"Missing Excel support file: {item}")
        output = target / item.name
        copyfile(item, output)
        result.append(output)
    return result

if __name__ == "__main__":
    sys.exit(main())
