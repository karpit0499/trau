"""Trau 1.0: error detection for tables from a few checked tuples and one chat message."""
__version__ = '1.0'

from .dataset import Dataset                                    # noqa: E402
from .detection import PARTS, Detection                         # noqa: E402
from .model import Model, check_model, server_models            # noqa: E402
from . import output                                            # noqa: E402

__all__ = ['Dataset', 'Detection', 'Model', 'PARTS', 'check_model', 'server_models', 'output']
