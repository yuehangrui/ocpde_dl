"""Operator learning models for PDE-constrained optimal control.

Provides DeepONet, FEDONet, FNO, MIMOONet, and MIMO-FEDONet
architectures for learning parameter-to-solution operators.
"""

from .deeponet import DeepONet, FEDONet
from .fno import FNO2d
from .mimoonet import MIMOONet, MIMOFEDONet

__all__ = [
    "DeepONet",
    "FEDONet",
    "FNO2d",
    "MIMOONet",
    "MIMOFEDONet",
]
