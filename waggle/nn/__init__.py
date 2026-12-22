"""Layers and the Module base class.

>>> model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))
"""
from waggle import functional
from waggle.nn.activations import GELU, Dropout, HardTanh, ReLU, Sigmoid, Tanh
from waggle.nn.attention import SelfAttention
from waggle.nn.conv import AvgPool2d, Conv2d, DepthwiseConv2d, MaxPool2d
from waggle.nn.linear import Embedding, EmbeddingSum, Flatten, Linear
from waggle.nn.module import Module, Parameter, Sequential
from waggle.nn.recurrent import GRU, RNN

__all__ = [
    "GELU", "GRU", "RNN", "AvgPool2d", "Conv2d", "DepthwiseConv2d", "Dropout", "Embedding", "EmbeddingSum",
    "Flatten", "HardTanh", "Linear", "MaxPool2d", "Module", "Parameter", "ReLU", "SelfAttention", "Sequential",
    "Sigmoid", "Tanh", "functional",
]
