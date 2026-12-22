"""Convolution and pooling layers for images [batch, height, width, channels]."""
from __future__ import annotations

from waggle import functional as F
from waggle.nn.linear import uniform
from waggle.nn.module import Module
from waggle.tensor import Tensor


def _pair(kernel: int | tuple[int, int]) -> tuple[int, int]:
    return (kernel, kernel) if isinstance(kernel, int) else (int(kernel[0]), int(kernel[1]))


class Conv2d(Module):
    """weight [out, kh, kw, in], bias [out]. Example: ``Conv2d(1, 8, 3, padding=1)``"""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int | tuple[int, int],
        stride: int = 1, padding: int = 0, bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = _pair(kernel_size), stride, padding
        fan_in = in_channels * self.kernel_size[0] * self.kernel_size[1]
        self.weight = uniform((out_channels, *self.kernel_size, in_channels), fan_in)
        self.bias = uniform((out_channels,), fan_in) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = F.conv2d(x, self.weight_for_use(), self.bias, self.stride, self.padding)
        return self.observe("output", out)


class DepthwiseConv2d(Module):
    """One kernel per channel: weight [c, kh, kw], bias [c]. Example: ``DepthwiseConv2d(8, 3)``"""

    def __init__(
        self, channels: int, kernel_size: int | tuple[int, int],
        stride: int = 1, padding: int = 0, bias: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size, self.stride, self.padding = _pair(kernel_size), stride, padding
        fan_in = self.kernel_size[0] * self.kernel_size[1]
        self.weight = uniform((channels, *self.kernel_size), fan_in)
        self.bias = uniform((channels,), fan_in) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = F.depthwise_conv2d(x, self.weight_for_use(), self.bias, self.stride, self.padding)
        return self.observe("output", out)


class _Pool(Module):
    def __init__(self, kernel_size: int, stride: int | None = None) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = kernel_size if stride is None else stride


class MaxPool2d(_Pool):
    """The largest value of each square. Example: ``MaxPool2d(2)``"""

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", F.max_pool2d(x, self.kernel_size, self.stride))


class AvgPool2d(_Pool):
    """The mean of each square. Example: ``AvgPool2d(2)``"""

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", F.avg_pool2d(x, self.kernel_size, self.stride))
