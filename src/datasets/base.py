"""Base colorization dataset for 1-channel L-condition."""

import torch
import random
from torch.utils.data import Dataset
from torchvision import transforms
from skimage.color import rgb2lab
from PIL import Image
import numpy as np
import pandas as pd


class ColorizationDataset(Dataset):
    """
    Dataset for image colorization with L-channel control.
    
    __getitem__ returns:
    - pixel_values: The target RGB image, normalized to [-1, 1].
    - control_image: The condition L-channel image (brightness), normalized to [0, 1].
    - input_ids: The tokenized text prompt.
    """

    def __init__(
        self,
        csv_file: str,
        image_root: str,
        tokenizer,
        resolution: int = 512,
        uncond_drop_prob: float = 0.3,
    ):
        """
        Args:
            csv_file: Path to CSV file with columns 'filename' and 'caption'
            image_root: Root directory containing images
            tokenizer: CLIP tokenizer for text encoding
            resolution: Image resolution (default 512)
            uncond_drop_prob: Probability of dropping color words for unconditional training
        """
        self.data = pd.read_csv(csv_file)
        self.image_root = image_root
        self.tokenizer = tokenizer
        self.resolution = resolution
        self.uncond_drop_prob = uncond_drop_prob

        # Color words for conditional/unconditional training
        self.color_words = {
            'charcoal', 'burgundy', 'tangerine', 'indigo', 'mauve', 'taupe', 'golden', 'amber',
            'orange', 'periwinkle', 'salmon', 'blue', 'emerald', 'tuscan', 'aquamarine', 'lavender',
            'denim', 'violet', 'crimson', 'vermilion', 'chartreuse', 'saffron', 'grey', 'lemon',
            'terracotta', 'gold', 'green', 'coral', 'magenta', 'brown', 'silver', 'purple', 'yellow',
            'beige', 'teal', 'verdigris', 'maroon', 'sapphire', 'red', 'cyan', 'cerulean', 'ultramarine',
            'rose', 'ivory', 'celadon', 'gray', 'cream', 'navy', 'forest', 'ochre', 'heliotrope',
            'fuchsia', 'scarlet', 'olive', 'khaki', 'bronze', 'mustard', 'bistre', 'pink',
            'puce', 'silvery', 'jade', 'mint', 'lime', 'ebony', 'azure'
        }

        # Spatial transforms (Resize and Center Crop)
        self.spatial_transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
        ])

        # Transform for target image (to tensor and normalize to [-1, 1])
        self.target_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        """Get a single sample."""
        item = self.data.iloc[idx]
        image_path = str(item.filename)
        text = str(item.caption)

        # Load image
        try:
            original_image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))

        # Apply spatial transforms
        processed_image_pil = self.spatial_transform(original_image)

        # Create target (RGB image normalized to [-1, 1])
        target_tensor = self.target_transform(processed_image_pil)

        # Create condition (L-channel from Lab color space)
        image_np = np.array(processed_image_pil)
        lab_image = rgb2lab(image_np)
        l_channel = lab_image[:, :, 0]  # Extract L-channel
        l_channel_normalized = l_channel / 100.0  # Normalize from [0, 100] to [0, 1]
        condition_tensor = torch.from_numpy(l_channel_normalized).float().unsqueeze(0)

        # Handle text prompt (optional unconditional training)
        if not any(word in text.lower() for word in self.color_words):
            if random.random() < self.uncond_drop_prob:
                text = ""  # Unconditional training

        input_ids = self.tokenizer(
            text,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]

        return {
            "pixel_values": target_tensor,
            "control_image": condition_tensor,
            "input_ids": input_ids,
        }
