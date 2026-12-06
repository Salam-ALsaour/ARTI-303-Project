"""Tests for the configuration loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from spam_detector.config import PROJECT_ROOT, load_config
from spam_detector.exceptions import ConfigError


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_example_config_loads_with_expected_values(config):
    assert config.model.alpha == 0.1
    assert config.model.threshold == 0.5
    assert config.model.test_size == 0.2
    assert config.raw_data_path == PROJECT_ROOT / "data" / "raw" / "SMSSpamCollection.tsv"
    assert config.raw_data_path.is_file()


def test_settings_left_out_keep_their_defaults(tmp_path):
    config = load_config(write_config(tmp_path, "model:\n  alpha: 0.5\n"))
    assert config.model.alpha == 0.5
    assert config.model.threshold == 0.5  # default
    assert config.features.ngram_max == 1  # whole section left out


def test_empty_file_gives_all_defaults(tmp_path):
    config = load_config(write_config(tmp_path, ""))
    assert config.model.cv_folds == 5


def test_misspelled_setting_is_reported_by_name(tmp_path):
    with pytest.raises(ConfigError, match="alpah"):
        load_config(write_config(tmp_path, "model:\n  alpah: 0.1\n"))


def test_unknown_section_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="modle"):
        load_config(write_config(tmp_path, "modle:\n  alpha: 0.1\n"))


@pytest.mark.parametrize(
    ("text", "setting"),
    [
        ("model:\n  threshold: 1.5\n", "model.threshold"),
        ("model:\n  test_size: 0\n", "model.test_size"),
        ("model:\n  alpha: -1\n", "model.alpha"),
        ("model:\n  alpha: lots\n", "model.alpha"),
        ("model:\n  cv_folds: 1\n", "model.cv_folds"),
        ("features:\n  ngram_max: 0\n", "features.ngram_max"),
        ("data:\n  max_upload_mb: 0\n", "data.max_upload_mb"),
        ("cleaning:\n  remove_duplicates: sometimes\n", "cleaning.remove_duplicates"),
        ("logging:\n  level: LOUD\n", "logging.level"),
    ],
)
def test_out_of_range_values_are_rejected(tmp_path, text, setting):
    with pytest.raises(ConfigError, match=setting):
        load_config(write_config(tmp_path, text))


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does_not_exist.yaml")


def test_invalid_yaml_raises(tmp_path):
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(write_config(tmp_path, "model: [unclosed\n"))
