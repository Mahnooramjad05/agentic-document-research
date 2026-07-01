"""File loaders for .txt, .md, and .pdf documents."""
from __future__ import annotations

from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_document_text(path: Path) -> str:
    """Load the raw text content of a single document, dispatching on extension."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return _load_pdf(path)
    raise ValueError(f"Unsupported file extension: {suffix}")


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader  # local import: keep pypdf optional at module load time

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def iter_domain_documents(root_dir: Path) -> list[tuple[str, Path]]:
    """Discover documents under `root_dir`, one subdirectory per domain.

    Returns a list of (domain, file_path) tuples for every supported file found in
    root_dir/<domain>/*.{txt,md,pdf}.
    """
    results: list[tuple[str, Path]] = []
    if not root_dir.exists():
        return results
    for domain_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        for file_path in sorted(domain_dir.iterdir()):
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append((domain_dir.name, file_path))
    return results
