"""Build a complete, predictable source ZIP without local secrets or caches."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / "stratflow.zip"

TOP_LEVEL = (
    ".env.example", ".gitignore", "LICENSE", "Makefile", "README.md",
    "environment.yml", "pyproject.toml", "requirements.in", "MANIFEST.in",
    "requirements-dev.in", "stratflow.bat", "setup.py",
)
FOLDERS = ("requirements", "src", "dashboard", "notebooks", "scripts", "tests", "docs", "config",
           "examples", "llm_config", "excel", "plugins")
INCLUDED_SUFFIXES = {".py", ".md", ".ipynb", ".yaml", ".csv", ".bas", ".xlsx", ".txt", ".in", ".toml"}
SKIP_PARTS = {
    "__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".ruff_cache",
    "build", "dist", ".venv", ".git",
}


def source_files() -> list[Path]:
    files = [ROOT / name for name in TOP_LEVEL]
    files.extend(path for path in (ROOT / ".github" / "workflows").glob("*.yml") if path.is_file())
    files.extend(path for path in (ROOT / ".vscode").glob("*.json") if path.is_file())
    for folder in FOLDERS:
        files.extend(
            path for path in (ROOT / folder).rglob("*")
            if path.is_file()
            and path.suffix in INCLUDED_SUFFIXES
            and not any(part in SKIP_PARTS or part.endswith(".egg-info")
                        for part in path.relative_to(ROOT).parts)
        )
    missing = [str(path.relative_to(ROOT)) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Project files missing: {missing}")
    if len(list((ROOT / "notebooks").glob("*.ipynb"))) < 27:
        raise ValueError("Expected at least 27 research and integration notebooks")
    return sorted(set(files))


def main() -> None:
    files = source_files()
    with ZipFile(ARCHIVE, mode="w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, arcname=str(Path("stratflow") / path.relative_to(ROOT)))
        invalid = archive.testzip()
        if invalid:
            raise ValueError(f"Archive validation failed for {invalid}")
    print(f"Packaged {len(files)} source files into {ARCHIVE}")


if __name__ == "__main__":
    main()

