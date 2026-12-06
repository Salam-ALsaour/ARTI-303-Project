"""Runs the whole workflow in order.

    Load -> Validate -> Clean -> Explore -> Visualize -> Transform
         -> (train and evaluate the AI model) -> Export -> Summary

``run_pipeline`` is used by the command-line script and by the Streamlit app,
so both always do exactly the same thing. ``classify_file`` is the shorter
route for new, unlabelled messages: Load -> Validate -> Clean -> predict.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from spam_detector.cleaning import CleaningReport, clean_messages
from spam_detector.config import Config
from spam_detector.data_loader import load_dataset, load_uploaded_file
from spam_detector.exploration import ExplorationResult, explore
from spam_detector.export import export_results
from spam_detector.model import (
    SpamClassifier,
    cross_validate_model,
    evaluate,
    find_misclassified,
    train_classifier,
)
from spam_detector.schema import MESSAGE
from spam_detector.summary import build_summary, format_summary, save_summary
from spam_detector.transform import TransformResult, transform
from spam_detector.validation import ValidationReport, validate_messages
from spam_detector.visualization import (
    make_exploration_figures,
    plot_confusion_matrix,
    plot_spam_words,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Everything a full run produced, step by step."""

    source_name: str
    raw: pd.DataFrame  # 1. Load
    validation: ValidationReport  # 2. Validate
    clean: pd.DataFrame  # 3. Clean
    cleaning: CleaningReport
    exploration: ExplorationResult  # 4. Explore
    figures: dict[str, Figure]  # 5. Visualize
    transformed: TransformResult  # 6. Transform
    classifier: SpamClassifier  # AI model
    test_probability: np.ndarray  # spam probability of every test message
    metrics: dict[str, Any]
    cross_validation: dict[str, Any] | None
    misclassified: pd.DataFrame
    exported: dict[str, Path]  # 7. Export
    summary: dict[str, Any]  # 8. Summary
    summary_text: str


@dataclass
class BatchResult:
    """The outcome of classifying an uploaded file of new messages."""

    source_name: str
    validation: ValidationReport
    cleaning: CleaningReport
    predictions: pd.DataFrame  # message, spam_probability, prediction


def run_pipeline(
    config: Config,
    data_path: str | Path | None = None,
    upload: tuple[bytes, str] | None = None,
    save: bool = True,
) -> PipelineResult:
    """Run every step of the workflow and return all intermediate results.

    Args:
        config: Settings from ``load_config()``.
        data_path: A labelled file on disk to use instead of the bundled dataset.
        upload: ``(bytes, filename)`` of a labelled file uploaded in the app.
            Takes priority over ``data_path``.
        save: Write the results to the output folder (steps 7 and 8). Set to
            False to keep everything in memory only.

    Raises:
        SpamDetectorError: With a readable message when the data cannot be
            loaded, is not usable, or the results cannot be written.
    """
    started = time.perf_counter()

    _log_step(1, "Load")
    if upload is not None:
        data, source_name = upload
        raw = load_uploaded_file(data, source_name, config.data.max_upload_mb)
    else:
        path = Path(data_path) if data_path is not None else config.raw_data_path
        source_name = path.name
        raw = load_dataset(path)

    _log_step(2, "Validate")
    validation = validate_messages(raw, for_training=True)
    validation.raise_if_invalid()

    _log_step(3, "Clean")
    clean, cleaning = clean_messages(raw, remove_duplicates=config.cleaning.remove_duplicates)

    _log_step(4, "Explore")
    exploration = explore(clean)

    _log_step(5, "Visualize")
    figures = make_exploration_figures(clean, exploration)

    _log_step(6, "Transform")
    transformed = transform(clean, config)

    logger.info("AI model: train, cross-validate and evaluate")
    model = train_classifier(transformed.X_train, transformed.y_train, config.model.alpha)
    classifier = SpamClassifier(transformed.vectorizer, model, config.model.threshold)
    cross_validation = cross_validate_model(transformed.train[MESSAGE], transformed.y_train, config)
    test_probability = model.predict_proba(transformed.X_test)[:, list(model.classes_).index(1)]
    metrics = evaluate(transformed.y_test, test_probability, config.model.threshold)
    misclassified = find_misclassified(transformed.test, test_probability, config.model.threshold)
    figures["confusion_matrix"] = plot_confusion_matrix(metrics["confusion"])
    figures["spam_words"] = plot_spam_words(classifier.strongest_spam_words())
    logger.info(
        "Test set: accuracy %.3f, precision %.3f, recall %.3f (baseline accuracy %.3f)",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["baseline_accuracy"],
    )

    _log_step(7, "Export")
    exported: dict[str, Path] = {}
    if save:
        exported = export_results(
            config.output_dir,
            clean,
            figures,
            classifier,
            {**metrics, "cross_validation": cross_validation},
        )
    else:
        logger.info("Saving is turned off; nothing was written")

    _log_step(8, "Summary")
    summary = build_summary(
        source_name=source_name,
        config=config,
        validation=validation,
        cleaning=cleaning,
        exploration=exploration,
        transformed=transformed,
        metrics=metrics,
        cross_validation=cross_validation,
        n_figures=len(figures),
        exported=exported,
    )
    if save:
        exported.update(save_summary(summary, config.output_dir))

    logger.info("Workflow finished in %.1f seconds", time.perf_counter() - started)
    return PipelineResult(
        source_name=source_name,
        raw=raw,
        validation=validation,
        clean=clean,
        cleaning=cleaning,
        exploration=exploration,
        figures=figures,
        transformed=transformed,
        classifier=classifier,
        test_probability=test_probability,
        metrics=metrics,
        cross_validation=cross_validation,
        misclassified=misclassified,
        exported=exported,
        summary=summary,
        summary_text=format_summary(summary),
    )


def classify_file(
    classifier: SpamClassifier,
    data: bytes,
    filename: str,
    config: Config,
    threshold: float | None = None,
) -> BatchResult:
    """Classify every message in an uploaded file.

    The file goes through the same Load, Validate and Clean steps as the
    training data. Labels are not needed; a label column is ignored.
    Duplicates are kept so that every usable row receives a result.

    Raises:
        SpamDetectorError: The file cannot be read or holds no usable messages.
    """
    raw = load_uploaded_file(data, filename, config.data.max_upload_mb)
    validation = validate_messages(raw, for_training=False)
    validation.raise_if_invalid()
    clean, cleaning = clean_messages(raw[[MESSAGE]], remove_duplicates=False)
    predictions = classifier.predict(clean[MESSAGE], threshold)
    logger.info(
        "Classified %d messages from %s: %d flagged as spam",
        len(predictions),
        filename,
        int((predictions["prediction"] == "spam").sum()),
    )
    return BatchResult(
        source_name=filename, validation=validation, cleaning=cleaning, predictions=predictions
    )


def _log_step(number: int, name: str) -> None:
    """Write one line to the log at the start of each workflow step."""
    logger.info("Step %d/8: %s", number, name)
