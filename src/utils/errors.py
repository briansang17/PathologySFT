"""Exceptions that stop a pipeline stage instead of dropping data quietly."""


class PipelineError(Exception):
    """A stage cannot continue without hiding a failure."""


class SchemaValidationError(Exception):
    """A generated object does not satisfy the pathology schema."""


class ExampleRejected(Exception):
    """One example failed validation and must be logged, not trained on."""
