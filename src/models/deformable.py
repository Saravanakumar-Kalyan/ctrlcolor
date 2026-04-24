"""Deformable convolution module for adaptive spatial modeling."""

import math
import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d


class PackedDeformConv2d(nn.Module):
    """
    Packed Deformable Convolution Layer.
    
    Combines learnable offset prediction with standard convolution,
    allowing the model to learn adaptive sampling locations.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
    ):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Kernel size (square)
            stride: Stride for the convolution
            padding: Padding for the convolution
            bias: Whether to use bias
        """
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size

        # Standard convolution weight and bias
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels, kernel_size, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        # Offset predictor: predicts 2D offsets for each kernel location
        # Output channels = 2 * kernel_area (x and y offset for each kernel point)
        self.offset_conv = nn.Conv2d(
            in_channels,
            2 * kernel_size * kernel_size,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize weights and biases."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

        # Initialize offsets to zero (starts as standard conv)
        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with deformable convolution.
        
        Args:
            x: Input tensor of shape (B, C_in, H, W)
            
        Returns:
            Output tensor of shape (B, C_out, H', W')
        """
        # Predict offsets
        offset = self.offset_conv(x)

        # Apply deformable convolution
        return deform_conv2d(
            x,
            offset,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
        )
