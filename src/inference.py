"""Shared inference utilities for ControlNet colorization."""

import json
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    UNet2DConditionModel,
    UniPCMultistepScheduler,
)
from PIL import Image
from skimage.color import lab2rgb, rgb2lab
from torchvision.ops import deform_conv2d


class PackedDeformConv2d(nn.Module):
    """Deformable convolution layer with learnable offsets."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size

        # Standard convolution weight/bias storage
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels, kernel_size, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        # Offset predictor: learns 2D offsets for each kernel point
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
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

        # Initialize offsets to zero (so it starts as a standard conv)
        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


def replace_decoder_with_deformable(unet: UNet2DConditionModel) -> UNet2DConditionModel:
    """Replace U-Net decoder layers with deformable convolutions."""
    for up_block in unet.up_blocks:
        if hasattr(up_block, "resnets"):
            for resnet in up_block.resnets:
                # Replace conv1
                if isinstance(resnet.conv1, nn.Conv2d):
                    original = resnet.conv1
                    resnet.conv1 = PackedDeformConv2d(
                        original.in_channels,
                        original.out_channels,
                        kernel_size=original.kernel_size[0],
                        stride=original.stride[0],
                        padding=original.padding[0],
                    )

                # Replace conv2
                if isinstance(resnet.conv2, nn.Conv2d):
                    original = resnet.conv2
                    resnet.conv2 = PackedDeformConv2d(
                        original.in_channels,
                        original.out_channels,
                        kernel_size=original.kernel_size[0],
                        stride=original.stride[0],
                        padding=original.padding[0],
                    )
    return unet


def load_controlnet_pipeline(
    controlnet_path: str,
    base_model_id: str,
    device: str,
    use_deformable: bool = False,
) -> StableDiffusionControlNetPipeline:
    """
    Load ControlNet pipeline with optional deformable convolutions.

    Args:
        controlnet_path: Path to the ControlNet checkpoint
        base_model_id: Base model ID from HuggingFace (e.g., 'runwayml/stable-diffusion-v1-5')
        device: Device to load models on ('cuda' or 'cpu')
        use_deformable: If True, load custom U-Net with deformable convolutions

    Returns:
        Loaded StableDiffusionControlNetPipeline
    """
    print("Loading ControlNet from safetensors...")

    # Load and patch ControlNet config
    controlnet_config_path = Path(controlnet_path) / "config.json"
    if not controlnet_config_path.exists():
        raise FileNotFoundError(
            f"ControlNet config.json not found at {controlnet_config_path}"
        )

    with open(controlnet_config_path, "r") as f:
        controlnet_config = json.load(f)

    # Apply patches needed for ControlNet initialization
    if controlnet_config.get("mid_block_type") is None:
        controlnet_config["mid_block_type"] = "UNetMidBlock2DCrossAttn"
    if "out_channels" in controlnet_config:
        controlnet_config.pop("out_channels")

    # Initialize ControlNet model
    controlnet = ControlNetModel.from_config(controlnet_config)

    # Load safetensors weights
    controlnet_weights_path = Path(controlnet_path) / "diffusion_pytorch_model.safetensors"
    if not controlnet_weights_path.exists():
        controlnet_weights_path = Path(controlnet_path) / "model.safetensors"
    
    if not controlnet_weights_path.exists():
        raise FileNotFoundError(
            f"ControlNet model weights not found at {controlnet_path}"
        )

    from safetensors import safe_open

    state_dict = {}
    with safe_open(controlnet_weights_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)

    # Handle input conv layer for 1-channel L input
    current_conv_in = controlnet.controlnet_cond_embedding.conv_in
    if current_conv_in.in_channels != 1:
        out_channels = current_conv_in.out_channels
        kernel_size = current_conv_in.kernel_size
        padding = (kernel_size[0] - 1) // 2
        controlnet.controlnet_cond_embedding.conv_in = nn.Conv2d(
            1, out_channels, kernel_size=kernel_size, padding=padding
        )

    controlnet.load_state_dict(state_dict, strict=False)
    controlnet.to(dtype=torch.float16)

    # Load U-Net (optionally with deformable layers)
    if use_deformable:
        print("Loading and patching Base U-Net with deformable convolutions...")
        unet = UNet2DConditionModel.from_pretrained(base_model_id, subfolder="unet")
        unet = replace_decoder_with_deformable(unet)

        # Try to load fine-tuned U-Net weights
        unet_weights_path = Path(controlnet_path) / "unet" / "diffusion_pytorch_model.safetensors"
        if unet_weights_path.exists():
            print(f"Loading fine-tuned U-Net weights from {unet_weights_path}...")
            with safe_open(unet_weights_path, framework="pt", device="cpu") as f:
                unet_state_dict = {key: f.get_tensor(key) for key in f.keys()}
            unet.load_state_dict(unet_state_dict, strict=False)
        else:
            alt_path = Path(controlnet_path) / "unet" / "pytorch_model.bin"
            if alt_path.exists():
                print(f"Loading fine-tuned U-Net weights from {alt_path}...")
                unet.load_state_dict(
                    torch.load(alt_path, map_location="cpu"), strict=False
                )

        unet.to(dtype=torch.float16)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_model_id,
            controlnet=controlnet,
            unet=unet,
            torch_dtype=torch.float16,
            safety_checker=None,
        )
    else:
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_model_id,
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None,
        )

    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    print("Models loaded successfully and moved to", device)
    return pipe


def preprocess_control_image(
    pil_image: Image.Image, resolution: int, device: str
) -> torch.Tensor:
    """
    Convert RGB/L-image to 1-channel L-tensor (normalized [0,1]).

    Args:
        pil_image: PIL Image
        resolution: Target resolution
        device: Device to place tensor on

    Returns:
        Control tensor of shape (1, 1, H, W)
    """
    pil_image = pil_image.convert("RGB").resize((resolution, resolution), Image.BILINEAR)

    image_np = np.array(pil_image)
    lab_image = rgb2lab(image_np)
    l_channel = lab_image[:, :, 0]  # Extract L channel
    l_normalized = l_channel / 100.0  # Normalize L from [0, 100] to [0, 1]

    control_tensor = (
        torch.from_numpy(l_normalized)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device, dtype=torch.float16)
    )
    return control_tensor


def get_lab_channels(
    pil_image: Image.Image, resolution: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert image to LAB color space and extract channels.

    Args:
        pil_image: PIL Image
        resolution: Target resolution

    Returns:
        Tuple of (L, a, b) numpy arrays
    """
    pil_image = pil_image.convert("RGB").resize((resolution, resolution), Image.LANCZOS)
    image_np = np.array(pil_image)
    lab_image = rgb2lab(image_np)
    return lab_image[:, :, 0], lab_image[:, :, 1], lab_image[:, :, 2]


def colorize_with_controlnet(
    input_image: Image.Image,
    pipeline: StableDiffusionControlNetPipeline,
    prompt: str,
    num_steps: int,
    guidance: float,
    resolution: int,
    device: str,
) -> Image.Image:
    """
    Run ControlNet inference and combine original L-channel with generated a/b channels.

    Args:
        input_image: PIL Image to colorize
        pipeline: Loaded StableDiffusionControlNetPipeline
        prompt: Text prompt for generation
        num_steps: Number of inference steps
        guidance: Guidance scale (CFG)
        resolution: Target resolution
        device: Device to run inference on

    Returns:
        Colorized PIL Image
    """
    if not prompt:
        prompt = ""

    print(f"Prompt: {prompt}")
    width, height = input_image.size

    # Get original L-channel from input
    original_L, _, _ = get_lab_channels(input_image, resolution)

    # Preprocess for ControlNet
    control_tensor = preprocess_control_image(input_image, resolution, device)

    # Run inference
    with torch.inference_mode():
        generated_image_pil = pipeline(
            prompt,
            image=control_tensor,
            num_inference_steps=num_steps,
            guidance_scale=guidance,
        ).images[0]

    # Extract generated a/b channels
    generated_L, generated_a, generated_b = get_lab_channels(
        generated_image_pil, resolution
    )

    # Combine L(original) + a(generated) + b(generated)
    combined_lab = np.stack(
        [original_L, generated_a, generated_b], axis=2
    )

    # Convert back to RGB
    combined_rgb_np = lab2rgb(combined_lab)

    output_image = Image.fromarray((combined_rgb_np * 255).astype(np.uint8))
    output_image = output_image.resize((width, height), Image.LANCZOS)

    return output_image


def process_strokes_canvas(
    canvas_dict: dict,
    resolution: int,
    device: str,
) -> torch.Tensor:
    """
    Extract 5-channel tensor from Gradio canvas (L + RGB strokes + mask).

    Args:
        canvas_dict: Gradio ImageEditor dictionary with 'background' and 'layers'
        resolution: Target resolution
        device: Device to place tensor on

    Returns:
        5-channel tensor of shape (1, 5, H, W): [L, R, G, B, mask]
    """
    if not canvas_dict or canvas_dict.get("background") is None:
        raise ValueError("Canvas must contain a background image")

    # Background (Original Image)
    bg = (
        canvas_dict["background"]
        .resize((resolution, resolution), Image.BILINEAR)
        .convert("RGB")
    )
    bg_np = np.array(bg)

    # Extract L-channel
    lab = rgb2lab(bg_np)
    l_channel = lab[:, :, 0] / 100.0  # [0, 1]

    # Strokes and Mask
    stroke_rgb = np.zeros_like(bg_np, dtype=np.float32)
    mask = np.zeros((resolution, resolution), dtype=np.float32)

    if canvas_dict.get("layers"):
        stroke_img = (
            canvas_dict["layers"][0]
            .resize((resolution, resolution), Image.BILINEAR)
            .convert("RGBA")
        )
        stroke_np = np.array(stroke_img)

        alpha = stroke_np[:, :, 3] > 0
        stroke_rgb[alpha] = stroke_np[alpha, :3].astype(np.float32) / 255.0
        mask[alpha] = 1.0

    # Convert to Tensors
    l_tensor = torch.from_numpy(l_channel).unsqueeze(0).float()
    stroke_tensor = torch.from_numpy(stroke_rgb).permute(2, 0, 1).float()
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()

    # Concatenate to form 5-channel input
    control_input = torch.cat([l_tensor, stroke_tensor, mask_tensor], dim=0)
    return control_input.unsqueeze(0).to(device, dtype=torch.float16)
