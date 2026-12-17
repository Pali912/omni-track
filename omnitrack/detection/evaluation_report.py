"""Save detection evaluation reports."""

import json
from pathlib import Path


def save_evaluation_report(
    report: dict,
    output_path: str | Path,
) -> Path:
    """Save an evaluation report as formatted JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with destination.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    return destination