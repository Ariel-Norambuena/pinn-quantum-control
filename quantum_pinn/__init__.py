"""Physics-informed pulse design with PyTorch and independent QuTiP validation."""

from .core import Problem, TrainingConfig, TrainingResult, make_problem, train
from .validation import validate_qutip

__all__ = ["Problem", "TrainingConfig", "TrainingResult", "make_problem", "train", "validate_qutip"]
