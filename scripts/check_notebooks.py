"""Validate and execute each notebook in a clean kernel, without modifying files."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    notebook_dir = Path(__file__).resolve().parents[1] / "notebooks"
    paths = sorted(notebook_dir.glob("*.ipynb"))
    if not paths:
        raise RuntimeError("No notebooks found")
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        NotebookClient(
            notebook, timeout=120, kernel_name="python3",
            resources={"metadata": {"path": str(notebook_dir)}},
        ).execute()
        print(f"PASS {path.name}", flush=True)


if __name__ == "__main__":
    main()
