"""
files.py — small helpers for reading datasets and organizing outputs.

Supported inputs: CSV, Excel (.xlsx), JSON, and PDF (text extraction
only, if the optional `pypdf` package is installed).
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "data"


def ensure_outputs() -> Path:
    """Create the outputs/ workspace folder if it does not exist."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


def load_dataset(path) -> pd.DataFrame:
    """Load a CSV / Excel / JSON file into a pandas DataFrame."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported file type: {suffix}. Use CSV, Excel or JSON.")


def extract_pdf_text(path) -> str:
    """
    Extract text from a PDF. Uses pypdf if installed; otherwise returns
    a clear message instead of crashing (graceful degradation).
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return ("pypdf is not installed, so PDF text extraction is unavailable. "
                "Install it with: pip install pypdf")
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def create_folder(name: str) -> Path:
    """Create a folder inside outputs/ (never outside the project)."""
    # Path(name).name strips any "../" tricks, keeping us inside outputs/.
    folder = ensure_outputs() / Path(name).name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def create_text_file(name: str, content: str = "") -> Path:
    """Create a text file inside outputs/ and return its path."""
    file_path = ensure_outputs() / Path(name).name
    file_path.write_text(content, encoding="utf-8")
    return file_path


def list_output_files() -> list:
    """List files in outputs/ (name + size in KB) for the file explorer."""
    ensure_outputs()
    files = []
    for p in sorted(OUTPUTS_DIR.rglob("*")):
        if p.is_file() and p.name != ".gitkeep":
            files.append({"name": str(p.relative_to(OUTPUTS_DIR)),
                          "size_kb": round(p.stat().st_size / 1024, 1)})
    return files
