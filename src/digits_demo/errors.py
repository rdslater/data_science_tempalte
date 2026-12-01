"""Custom exceptions for *expected* failures.

Raise these when you can tell the user exactly what is wrong and how to fix it
(bad input file, missing model, bad config). The entrypoints catch them, log a
clean one-line error, and exit with code 2.

Anything else (a real bug) is NOT caught specially: it is logged with its full
traceback and exits with code 1.
"""


class ProjectError(Exception):
    """Base class for expected, user-fixable errors."""


class ConfigError(ProjectError):
    """The config file is missing or invalid."""


class DataValidationError(ProjectError):
    """Input data does not match the expected schema.

    PII rule: messages may name columns and count rows, but must NEVER include
    actual cell values.
    """


class ModelArtifactError(ProjectError):
    """The trained model or its metadata is missing or unusable."""
