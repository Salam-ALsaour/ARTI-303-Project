"""Step 7 of the workflow: Export.

Saves the results of a run so they can be inspected, shared or reused:

* ``cleaned_messages.csv``  the cleaned data with its length measures
* ``figures/*.png``         every chart
* ``model.joblib``          the trained classifier
* ``metrics.json``          the evaluation numbers
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

from spam_detector.exceptions import ExportError
from spam_detector.exploration import add_text_measures
from spam_detector.model import SpamClassifier

logger = logging.getLogger(__name__)

# "utf-8-sig" adds a marker that lets Excel show characters such as £ correctly.
CSV_ENCODING = "utf-8-sig"


def export_results(
    output_dir: Path,
    clean: pd.DataFrame,
    figures: dict[str, Figure],
    classifier: SpamClassifier,
    metrics: dict[str, Any],
) -> dict[str, Path]:
    """Write all results of a run into ``output_dir``.

    Returns:
        A dictionary from a short name ("cleaned_data", "model", ...) to the
        path of the file that was written.

    Raises:
        ExportError: The folder or a file could not be written.
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        written = {
            "cleaned_data": save_table(
                add_text_measures(clean), output_dir / "cleaned_messages.csv"
            ),
            "metrics": save_json(metrics, output_dir / "metrics.json"),
        }
        written.update(save_figures(figures, output_dir / "figures"))
    except OSError as exc:
        raise ExportError(f"Could not write results to {output_dir}: {exc}") from exc
    written["model"] = classifier.save(output_dir / "model.joblib")
    logger.info("Exported %d files to %s", len(written), output_dir)
    return written


def save_table(table: pd.DataFrame, path: Path) -> Path:
    """Save a table as CSV."""
    table.to_csv(path, index=False, encoding=CSV_ENCODING)
    return path


def save_json(content: dict[str, Any], path: Path) -> Path:
    """Save a dictionary as readable JSON."""
    path.write_text(
        json.dumps(content, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return path


def save_figures(figures: dict[str, Figure], directory: Path) -> dict[str, Path]:
    """Save every figure as ``<name>.png`` and return the paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, figure in figures.items():
        path = directory / f"{name}.png"
        figure.savefig(path, dpi=160, facecolor="white")
        paths[f"figure_{name}"] = path
    return paths


def table_to_csv_bytes(table: pd.DataFrame) -> bytes:
    """Return a table as CSV bytes, for a download button."""
    return table.to_csv(index=False).encode(CSV_ENCODING)
