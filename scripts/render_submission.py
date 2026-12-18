"""Refresh an executed submission notebook using the project Python."""

import argparse
import sys
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "notebook",
        nargs="?",
        default="material_characterization",
        choices=(
            "material_characterization",
            "general_workflow",
            "brass_report",
            "polymer_report",
            "wire_report",
        ),
    )
    name = parser.parse_args().notebook
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / f"{name}.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    kernel = KernelManager(kernel_name="python3")
    kernel.kernel_spec.argv[0] = sys.executable
    NotebookClient(notebook, km=kernel, timeout=180).execute(
        cwd=str(notebook_path.parent)
    )
    nbformat.validate(notebook)
    nbformat.write(notebook, notebook_path)
    print(f"Rendered {notebook_path.name}")


if __name__ == "__main__":
    main()
