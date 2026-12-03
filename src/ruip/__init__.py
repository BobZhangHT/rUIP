"""Public entry points for fixed-specification robust historical borrowing."""

from .model import RUIP, DesignInformation, Posterior
from .numerics import NumericalError

__all__ = ["DesignInformation", "NumericalError", "Posterior", "RUIP"]
__version__ = "0.3.0"
