"""Task interface and pathology dataset loaders."""

from tts.tasks.base import Task
from tts.tasks.pathology import PathologyTask, SchemaSpec, load_schema_spec

__all__ = ["Task", "PathologyTask", "SchemaSpec", "load_schema_spec"]
