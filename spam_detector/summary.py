"""Step 8 of the workflow: Summary.

Collects the key facts of a run in one place: as a dictionary (saved as
``summary.json``) and as a short readable report (saved as ``summary.md``
and shown at the end of the workflow in the app).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from spam_detector.cleaning import CleaningReport
from spam_detector.config import PROJECT_ROOT, Config
from spam_detector.exceptions import ExportError
from spam_detector.exploration import ExplorationResult
from spam_detector.export import save_json
from spam_detector.schema import HAM, SPAM
from spam_detector.transform import TransformResult
from spam_detector.validation import ValidationReport

logger = logging.getLogger(__name__)


def build_summary(
    source_name: str,
    config: Config,
    validation: ValidationReport,
    cleaning: CleaningReport,
    exploration: ExplorationResult,
    transformed: TransformResult,
    metrics: dict[str, Any],
    cross_validation: dict[str, Any] | None,
    n_figures: int,
    exported: dict[str, Path],
) -> dict[str, Any]:
    """Gather the headline numbers of every step into one dictionary."""
    classes = {
        label: {"messages": int(row["messages"]), "percent": float(row["percent"])}
        for label, row in exploration.class_counts.iterrows()
    }
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": source_name,
        "config_file": Path(config.source).name,
        "load": {"rows": validation.n_rows, "columns": validation.columns},
        "validate": {"passed": validation.is_valid, "issues_found": dict(validation.issue_counts)},
        "clean": {
            "rows_kept": cleaning.rows_out,
            "rows_removed": cleaning.rows_removed,
            "duplicates_removed": cleaning.dropped_duplicates,
            "messages_tidied": cleaning.messages_modified,
        },
        "explore": {"classes": classes},
        "visualize": {"figures": n_figures},
        "transform": {
            "training_messages": len(transformed.train),
            "test_messages": len(transformed.test),
            "vocabulary_size": transformed.n_words,
        },
        "model": {
            "type": "Multinomial Naive Bayes on TF-IDF word weights",
            "alpha": config.model.alpha,
            "threshold": metrics["threshold"],
            "test_metrics": metrics,
            "cross_validation": cross_validation,
        },
        "export": {
            "folder": _relative(config.output_dir) if exported else None,
            "files": {name: _relative(path) for name, path in exported.items()},
        },
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Turn the summary dictionary into a short Markdown report."""
    clean, model = summary["clean"], summary["model"]
    metrics = model["test_metrics"]
    classes = summary["explore"]["classes"]
    issues = [
        f"{count:,} {name.replace('_', ' ')}"
        for name, count in summary["validate"]["issues_found"].items()
        if count
    ]
    class_text = " and ".join(
        f"{classes[label]['messages']:,} {name} ({classes[label]['percent']:.1f}%)"
        for label, name in ((HAM, "normal"), (SPAM, "spam"))
        if label in classes
    )
    export = summary["export"]
    export_text = (
        f"{len(export['files'])} files written to `{export['folder']}/`"
        if export["files"]
        else "Skipped (nothing was saved in this run)"
    )
    rows = [
        ("1. Load", f"{summary['load']['rows']:,} rows read from `{summary['source']}`"),
        (
            "2. Validate",
            "Passed. Fixable issues found: " + (", ".join(issues) if issues else "none"),
        ),
        (
            "3. Clean",
            f"{clean['rows_kept']:,} rows kept; {clean['rows_removed']:,} removed "
            f"({clean['duplicates_removed']:,} duplicates); {clean['messages_tidied']:,} messages tidied",
        ),
        ("4. Explore", class_text),
        ("5. Visualize", f"{summary['visualize']['figures']} charts drawn"),
        (
            "6. Transform",
            f"{summary['transform']['training_messages']:,} training and "
            f"{summary['transform']['test_messages']:,} test messages; "
            f"vocabulary of {summary['transform']['vocabulary_size']:,} words",
        ),
        (
            "AI model",
            f"Accuracy {metrics['accuracy']:.1%}, precision {metrics['precision']:.1%}, "
            f"recall {metrics['recall']:.1%}, F1 {metrics['f1']:.1%} on {metrics['n_test']:,} test messages "
            f'(always answering "not spam" would score {metrics["baseline_accuracy"]:.1%} accuracy)',
        ),
        ("7. Export", export_text),
        ("8. Summary", "This report"),
    ]
    lines = [
        "### Run summary",
        "",
        f"Generated {summary['generated_at'].replace('T', ' ')} using `{summary['config_file']}`.",
        "",
        "| Step | Result |",
        "| --- | --- |",
    ]
    lines += [f"| {step} | {result} |" for step, result in rows]
    return "\n".join(lines) + "\n"


def save_summary(summary: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write ``summary.json`` and ``summary.md`` and return their paths."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = save_json(summary, output_dir / "summary.json")
        text_path = output_dir / "summary.md"
        text_path.write_text(format_summary(summary), encoding="utf-8")
    except OSError as exc:
        raise ExportError(f"Could not write the summary to {output_dir}: {exc}") from exc
    logger.info("Summary written to %s", text_path)
    return {"summary_json": json_path, "summary_text": text_path}


def _relative(path: Path) -> str:
    """Show a path relative to the project folder when possible."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)
