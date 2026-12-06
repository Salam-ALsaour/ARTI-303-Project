"""Tests for the whole workflow, steps 7 and 8 (Export, Summary) and the example inputs."""

from __future__ import annotations

import json

import pandas as pd
import pytest

import run_pipeline as command_line
from spam_detector.config import PROJECT_ROOT
from spam_detector.exceptions import SpamDetectorError
from spam_detector.pipeline import classify_file, run_pipeline

SAMPLES = PROJECT_ROOT / "data" / "samples"


def test_full_run_writes_every_output(config_with_tmp_output):
    result = run_pipeline(config_with_tmp_output)
    output_dir = config_with_tmp_output.output_dir

    expected_files = [
        "cleaned_messages.csv",
        "metrics.json",
        "model.joblib",
        "summary.json",
        "summary.md",
        "figures/class_balance.png",
        "figures/message_lengths.png",
        "figures/top_words.png",
        "figures/confusion_matrix.png",
        "figures/spam_words.png",
    ]
    for name in expected_files:
        assert (output_dir / name).stat().st_size > 0, name
    assert len(result.exported) == len(expected_files)

    cleaned = pd.read_csv(output_dir / "cleaned_messages.csv")
    assert list(cleaned.columns) == ["label", "message", "char_count", "word_count"]
    assert len(cleaned) == 5160

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["accuracy"] == pytest.approx(result.metrics["accuracy"])
    assert metrics["cross_validation"]["folds"] == 5

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["load"]["rows"] == 5574
    assert summary["clean"]["rows_kept"] == 5160
    assert summary["transform"]["training_messages"] + summary["transform"]["test_messages"] == 5160


def test_summary_text_mentions_all_eight_steps(pipeline_result):
    text = pipeline_result.summary_text
    for step in (
        "1. Load",
        "2. Validate",
        "3. Clean",
        "4. Explore",
        "5. Visualize",
        "6. Transform",
        "7. Export",
        "8. Summary",
        "AI model",
    ):
        assert step in text


def test_nothing_is_written_when_saving_is_off(pipeline_result):
    assert pipeline_result.exported == {}
    assert pipeline_result.summary["export"]["files"] == {}


def test_results_are_reproducible(pipeline_result, config):
    again = run_pipeline(config, save=False)
    assert again.metrics == pipeline_result.metrics
    assert again.clean.equals(pipeline_result.clean)


def test_workflow_runs_on_a_users_own_labelled_file(config_with_tmp_output):
    result = run_pipeline(config_with_tmp_output, data_path=SAMPLES / "sample_labeled.csv")
    assert result.source_name == "sample_labeled.csv"
    assert result.exploration.class_counts["messages"].to_dict() == {"ham": 15, "spam": 15}
    assert len(result.transformed.test) == 6
    assert 0.0 <= result.metrics["accuracy"] <= 1.0


def test_workflow_accepts_an_upload(config):
    data = (SAMPLES / "sample_labeled.csv").read_bytes()
    result = run_pipeline(config, upload=(data, "my_upload.csv"), save=False)
    assert result.source_name == "my_upload.csv"
    assert len(result.clean) == 30


@pytest.mark.parametrize(
    ("filename", "expected_error"),
    [
        ("invalid_empty.csv", "is empty"),
        ("invalid_missing_column.csv", "No message column"),
        ("invalid_too_few_labeled.csv", "at least 10 usable messages of each kind"),
        ("sample_messages.csv", "No label column"),  # fine for checking, not for training
    ],
)
def test_unusable_training_files_stop_the_workflow_with_a_reason(config, filename, expected_error):
    with pytest.raises(SpamDetectorError, match=expected_error):
        run_pipeline(config, data_path=SAMPLES / filename, save=False)


# ---------------------------------------------------------- Checking new files


def test_sample_file_gets_the_documented_predictions(pipeline_result, config):
    data = (SAMPLES / "sample_messages.csv").read_bytes()
    batch = classify_file(pipeline_result.classifier, data, "sample_messages.csv", config)
    predictions = batch.predictions
    assert len(predictions) == 14
    # Rows alternate spam, normal for the first twelve messages.
    assert predictions["prediction"].tolist()[:12] == ["spam", "ham"] * 6
    # The last two are modern scams the 2011 training data does not cover: both are missed.
    assert predictions["prediction"].tolist()[12:] == ["ham", "ham"]


def test_plain_text_sample_is_classified(pipeline_result, config):
    data = (SAMPLES / "sample_messages.txt").read_bytes()
    batch = classify_file(pipeline_result.classifier, data, "sample_messages.txt", config)
    assert batch.predictions["prediction"].tolist() == ["spam", "ham", "spam", "ham", "ham"]


def test_messy_sample_is_tidied_and_every_usable_row_gets_a_result(pipeline_result, config):
    data = (SAMPLES / "messy_messages.csv").read_bytes()
    batch = classify_file(pipeline_result.classifier, data, "messy_messages.csv", config)
    counts = batch.validation.issue_counts
    assert counts["missing_message"] == 1
    assert counts["empty_message"] == 1
    assert counts["html_entities"] == 2
    assert counts["extra_columns"] == 2
    assert batch.cleaning.rows_removed == 2
    assert len(batch.predictions) == 5  # the repeated message is kept: every row gets a result
    assert batch.predictions["message"].iloc[0] == "Claim your FREE prize now! Call 09061701461"
    assert batch.predictions["prediction"].tolist() == ["spam", "ham", "ham", "ham", "spam"]


@pytest.mark.parametrize(
    ("filename", "expected_error"),
    [("invalid_empty.csv", "is empty"), ("invalid_missing_column.csv", "No message column")],
)
def test_unusable_files_are_rejected_when_checking(
    pipeline_result, config, filename, expected_error
):
    data = (SAMPLES / filename).read_bytes()
    with pytest.raises(SpamDetectorError, match=expected_error):
        classify_file(pipeline_result.classifier, data, filename, config)


def test_a_label_column_is_ignored_when_checking(pipeline_result, config):
    data = (SAMPLES / "sample_labeled.csv").read_bytes()
    batch = classify_file(pipeline_result.classifier, data, "sample_labeled.csv", config)
    assert list(batch.predictions.columns) == ["message", "spam_probability", "prediction"]
    assert len(batch.predictions) == 30


# ---------------------------------------------------------------- Command line


def test_command_line_succeeds_and_prints_the_summary(capsys):
    exit_code = command_line.main(["--no-save", "--message", "Win a free prize, call now"])
    printed = capsys.readouterr().out
    assert exit_code == 0
    assert "Run summary" in printed
    assert "Result:  SPAM" in printed


def test_command_line_reports_a_bad_data_file(tmp_path):
    assert command_line.main(["--no-save", "--data", str(tmp_path / "missing.csv")]) == 1


def test_command_line_reports_a_bad_config(tmp_path, capsys):
    bad = tmp_path / "config.yaml"
    bad.write_text("model:\n  threshold: 7\n", encoding="utf-8")
    assert command_line.main(["--config", str(bad)]) == 1
    assert "model.threshold" in capsys.readouterr().err
