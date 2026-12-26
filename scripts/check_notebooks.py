"""Validate and execute each notebook in a clean kernel, without modifying files."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    notebook_dir = Path(__file__).resolve().parents[1] / "notebooks"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autodiff", action="store_true", help="Execute optional framework notebooks only.")
    args = parser.parse_args()
    if args.autodiff:
        notebook_dir = notebook_dir / "optional"
    else:
        print("Core notebooks only; run --autodiff for optional framework lessons.", flush=True)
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
        # Report only explicitly tagged synthetic summary cells for auditability.
        for cell in notebook.cells:
            if "ci-summary" in cell.metadata.get("tags", []):
                for output in cell.get("outputs", []):
                    if output.output_type == "stream" and output.name == "stdout":
                        print(output.text.rstrip(), flush=True)
        print(f"PASS {path.name}", flush=True)


if __name__ == "__main__":
    main()
