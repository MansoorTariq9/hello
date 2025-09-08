"""
HSI-Gaussian: Hyperspectral Imaging 3D Reconstruction
Adaptation of GaussianAnything for HSI data
"""

__version__ = "0.1.0"
__author__ = "HSI-Gaussian Team"

# Re-export available subpackages
from .data import *  # noqa: F401,F403
from .models import *  # noqa: F401,F403
from .utils import *  # noqa: F401,F403
from .pose_estimation import *  # noqa: F401,F403
