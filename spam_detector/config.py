"""Configuration.

Every adjustable setting lives in one YAML file so nothing is hard-coded in
the workflow. ``load_config()`` looks for ``config.yaml`` in the project
folder and falls back to ``config.example.yaml``, so the project runs straight
after cloning. Values are checked on load, and a wrong value raises a
``ConfigError`` that names the setting.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from spam_detector.exceptions import ConfigError

logger = logging.getLogger(__name__)

# The folder that contains app.py, config.example.yaml and the data folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILES = ("config.yaml", "config.example.yaml")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(frozen=True)
class DataConfig:
    """Where the data is and how much the app accepts."""

    raw_path: str = "data/raw/SMSSpamCollection.tsv"
    max_upload_mb: float = 5.0
    max_message_chars: int = 1000


@dataclass(frozen=True)
class CleaningConfig:
    """Options for the Clean step."""

    remove_duplicates: bool = True


@dataclass(frozen=True)
class FeatureConfig:
    """Options for turning text into numbers (TF-IDF) in the Transform step."""

    ngram_max: int = 1
    min_df: int = 1
    max_features: int | None = None


@dataclass(frozen=True)
class ModelConfig:
    """Options for training and evaluating the Naive Bayes model."""

    alpha: float = 0.1
    threshold: float = 0.5
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5


@dataclass(frozen=True)
class OutputConfig:
    """Where the Export step writes its files."""

    directory: str = "outputs"


@dataclass(frozen=True)
class LoggingConfig:
    """How much to log and where."""

    level: str = "INFO"
    file: str | None = "logs/app.log"


@dataclass(frozen=True)
class Config:
    """All settings, grouped by the part of the project that uses them."""

    data: DataConfig = field(default_factory=DataConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    source: str = "built-in defaults"

    @property
    def raw_data_path(self) -> Path:
        """Full path of the bundled dataset."""
        return resolve_path(self.data.raw_path)

    @property
    def output_dir(self) -> Path:
        """Full path of the folder the Export step writes to."""
        return resolve_path(self.outputs.directory)

    @property
    def log_file(self) -> Path | None:
        """Full path of the log file, or None when file logging is off."""
        return resolve_path(self.logging.file) if self.logging.file else None


_SECTIONS = {
    "data": DataConfig,
    "cleaning": CleaningConfig,
    "features": FeatureConfig,
    "model": ModelConfig,
    "outputs": OutputConfig,
    "logging": LoggingConfig,
}


def resolve_path(path: str | Path) -> Path:
    """Turn a path from the config into a full path inside the project folder."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path | None = None) -> Config:
    """Read, check and return the configuration.

    Args:
        path: A specific YAML file. When omitted, ``config.yaml`` is used if it
            exists, otherwise ``config.example.yaml``.

    Raises:
        ConfigError: The file is missing, is not valid YAML, contains a setting
            that does not exist, or a value is out of range.
    """
    config_file = _find_config_file(path)
    if config_file is None:
        logger.warning("No configuration file found; using built-in defaults.")
        config = Config()
    else:
        config = _config_from_dict(_read_yaml(config_file), source=str(config_file))
    _validate(config)
    logger.debug("Configuration loaded from %s", config.source)
    return config


def _find_config_file(path: str | Path | None) -> Path | None:
    """Return the config file to use, or None if there is none."""
    if path is not None:
        candidate = Path(path)
        if not candidate.is_absolute() and not candidate.exists():
            candidate = PROJECT_ROOT / candidate
        if not candidate.is_file():
            raise ConfigError(f"Configuration file not found: {path}")
        return candidate
    for name in DEFAULT_CONFIG_FILES:
        candidate = PROJECT_ROOT / name
        if candidate.is_file():
            return candidate
    return None


def _read_yaml(config_file: Path) -> dict[str, Any]:
    """Read a YAML file and make sure it holds a mapping of sections."""
    try:
        content = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Could not read {config_file}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{config_file.name} is not valid YAML: {exc}") from exc
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ConfigError(f"{config_file.name} must contain sections such as 'model:' and 'data:'.")
    return content


def _config_from_dict(raw: dict[str, Any], source: str) -> Config:
    """Build a Config from the parsed YAML, rejecting unknown names."""
    unknown = sorted(set(raw) - set(_SECTIONS))
    if unknown:
        raise ConfigError(
            f"Unknown section(s) in the configuration: {', '.join(map(str, unknown))}. "
            f"Allowed sections: {', '.join(_SECTIONS)}."
        )
    sections = {name: _build_section(cls, raw.get(name), name) for name, cls in _SECTIONS.items()}
    return Config(source=source, **sections)


def _build_section(section_class: type, values: Any, name: str) -> Any:
    """Create one settings group, using defaults for anything not given."""
    if values is None:
        return section_class()
    if not isinstance(values, dict):
        raise ConfigError(f"Section '{name}' must be a list of 'setting: value' lines.")
    allowed = [f.name for f in dataclasses.fields(section_class)]
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ConfigError(
            f"Unknown setting(s) in section '{name}': {', '.join(map(str, unknown))}. "
            f"Allowed settings: {', '.join(allowed)}."
        )
    return section_class(**values)


def _check_number(
    name: str,
    value: Any,
    *,
    above: float | None = None,
    at_least: float | None = None,
    below: float | None = None,
    whole: bool = False,
) -> None:
    """Raise ConfigError unless ``value`` is a number inside the allowed range."""
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not is_number or (whole and not isinstance(value, int)):
        kind = "a whole number" if whole else "a number"
        raise ConfigError(f"Setting '{name}' must be {kind}, but it is {value!r}.")
    if above is not None and not value > above:
        raise ConfigError(f"Setting '{name}' must be greater than {above}, but it is {value}.")
    if at_least is not None and not value >= at_least:
        raise ConfigError(f"Setting '{name}' must be at least {at_least}, but it is {value}.")
    if below is not None and not value < below:
        raise ConfigError(f"Setting '{name}' must be less than {below}, but it is {value}.")


def _validate(config: Config) -> None:
    """Check every value so mistakes are reported before any work starts."""
    if not isinstance(config.data.raw_path, str) or not config.data.raw_path.strip():
        raise ConfigError("Setting 'data.raw_path' must be the path of the dataset file.")
    _check_number("data.max_upload_mb", config.data.max_upload_mb, above=0)
    _check_number("data.max_message_chars", config.data.max_message_chars, at_least=1, whole=True)

    if not isinstance(config.cleaning.remove_duplicates, bool):
        raise ConfigError("Setting 'cleaning.remove_duplicates' must be true or false.")

    _check_number("features.ngram_max", config.features.ngram_max, at_least=1, below=4, whole=True)
    _check_number("features.min_df", config.features.min_df, at_least=1, whole=True)
    if config.features.max_features is not None:
        _check_number("features.max_features", config.features.max_features, at_least=1, whole=True)

    _check_number("model.alpha", config.model.alpha, above=0)
    _check_number("model.threshold", config.model.threshold, above=0, below=1)
    _check_number("model.test_size", config.model.test_size, above=0, below=1)
    _check_number("model.random_state", config.model.random_state, at_least=0, whole=True)
    _check_number("model.cv_folds", config.model.cv_folds, at_least=2, whole=True)

    if not isinstance(config.outputs.directory, str) or not config.outputs.directory.strip():
        raise ConfigError("Setting 'outputs.directory' must be a folder name.")

    if str(config.logging.level).upper() not in LOG_LEVELS:
        raise ConfigError(
            f"Setting 'logging.level' must be one of {', '.join(LOG_LEVELS)}, "
            f"but it is {config.logging.level!r}."
        )
    if config.logging.file is not None and not isinstance(config.logging.file, str):
        raise ConfigError("Setting 'logging.file' must be a file path, or null to turn it off.")
