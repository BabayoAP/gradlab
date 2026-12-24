"""gradlab: automatic differentiation and neural networks from scratch in NumPy."""

from . import data, losses, nn, optim
from .gradcheck import gradcheck
from .tensor import Tensor, concat, conv2d, logsumexp, max_pool2d, no_grad, softmax, tensor
from .train import accuracy, fit

__all__ = [
    "Tensor",
    "tensor",
    "no_grad",
    "softmax",
    "logsumexp",
    "concat",
    "conv2d",
    "max_pool2d",
    "gradcheck",
    "fit",
    "accuracy",
    "nn",
    "optim",
    "losses",
    "data",
]
__version__ = "0.3.0"
