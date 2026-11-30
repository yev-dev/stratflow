"""Package editable YAML catalogues into wheels without maintaining duplicate source files.

The source checkout is authoritative: config/ = application settings;
llm_config/ = prompts and agents. Wheel bundles are generated at build time.
"""
from pathlib import Path
from shutil import copy2
from setuptools import setup
from setuptools.command.build_py import build_py

class BuildWithYaml(build_py):
    def run(self):
        super().run()
        base = Path(__file__).resolve().parent
        for folder in ("config", "llm_config"):
            output = Path(self.build_lib) / "stratflow" / folder
            output.mkdir(parents=True, exist_ok=True)
            for source in (base / folder).glob("*.yaml"):
                copy2(source, output / source.name)
        # Include the macro-free workbook and VBA command bridge in installed
        # wheels so Excel setup is possible without retaining the source ZIP.
        excel_out = Path(self.build_lib) / "stratflow" / "excel" / "assets"
        excel_out.mkdir(parents=True, exist_ok=True)
        for source in (base / "excel").glob("*.xlsx"):
            copy2(source, excel_out / source.name)
        copy2(base / "excel" / "README.md", excel_out / "README.md")
        for source in (base / "excel" / "vba").glob("*.bas"):
            copy2(source, excel_out / source.name)

setup(cmdclass={"build_py": BuildWithYaml})
