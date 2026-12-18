"""Check the published walkthrough against the saved source reports without raw data."""

import ast
import base64
import json
from collections import Counter
from pathlib import Path


def test_walkthrough_uses_current_report_figures():
    folder = Path(__file__).resolve().parents[1] / "notebooks"

    def cells(stem):
        return json.loads((folder / f"{stem}.ipynb").read_bytes())["cells"]

    def figure(cell):
        images = [
            base64.b64decode(output["data"]["image/png"])
            for output in cell["outputs"]
            if "image/png" in output.get("data", {})
        ]
        assert len(images) == 1
        return images[0]

    counts = Counter()
    for cell in cells("material_characterization"):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or not source.startswith("show_evidence("):
            continue
        call = ast.parse(source.strip(), mode="eval").body
        material, identifier = map(ast.literal_eval, call.args)
        report = cells(f"{material}_report")
        original = next(row for row in report if row["id"] == identifier)
        assert figure(cell) == figure(original), (
            f"Refresh material_characterization after updating {material}_report"
        )
        counts[material] += 1
    assert counts == {"brass": 2, "polymer": 2, "wire": 2}

