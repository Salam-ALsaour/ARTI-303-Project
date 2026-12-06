"""Shared test fixtures.

The real dataset is small and the whole workflow runs in about a second, so
the tests use the real data instead of mocks. Expensive results are created
once per test session and reused.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from spam_detector.config import PROJECT_ROOT, Config, OutputConfig, load_config
from spam_detector.data_loader import load_dataset
from spam_detector.pipeline import PipelineResult, run_pipeline


@pytest.fixture(scope="session")
def config() -> Config:
    """The configuration the project ships with."""
    return load_config(PROJECT_ROOT / "config.example.yaml")


@pytest.fixture(scope="session")
def raw_dataset(config: Config) -> pd.DataFrame:
    """The bundled dataset exactly as the Load step returns it."""
    return load_dataset(config.raw_data_path)


@pytest.fixture(scope="session")
def pipeline_result(config: Config) -> PipelineResult:
    """One full run of the workflow, without writing files."""
    return run_pipeline(config, save=False)


@pytest.fixture
def config_with_tmp_output(config: Config, tmp_path: Path) -> Config:
    """The shipped configuration, but writing to a temporary folder."""
    return dataclasses.replace(config, outputs=OutputConfig(directory=str(tmp_path / "outputs")))


@pytest.fixture
def messy_frame() -> pd.DataFrame:
    """A tiny labelled table with one example of every problem we handle."""
    return pd.DataFrame(
        {
            "label": ["ham", "ham", "SPAM ", "maybe", None, "ham", "ham", "ham", "spam"],
            "message": [
                "hello there",  # fine
                "hello there",  # exact duplicate
                "  win   a prize ",  # extra spaces, label needs normalising
                "label is not ham or spam",
                "label is missing",
                None,  # message is missing
                "   ",  # blank message
                "fish &amp; chips",  # HTML code
                "it\x92s yours",  # mis-encoded apostrophe
            ],
        },
        dtype=object,
    )
