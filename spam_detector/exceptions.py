"""Custom exceptions.

Every error the project raises on purpose inherits from ``SpamDetectorError``.
The app and the command-line script catch that one class and show its message
to the user, so a bad file produces a clear sentence instead of a traceback.
"""


class SpamDetectorError(Exception):
    """Base class for all expected errors in this project."""


class ConfigError(SpamDetectorError):
    """The configuration file is missing, unreadable, or has an invalid value."""


class DataLoadError(SpamDetectorError):
    """A data file could not be read (missing, empty, too large, wrong type)."""


class DataValidationError(SpamDetectorError):
    """The data was read but cannot be used (for example, no message column)."""


class ModelError(SpamDetectorError):
    """The model could not be trained, saved, loaded, or used."""


class ExportError(SpamDetectorError):
    """Results could not be written to disk."""
