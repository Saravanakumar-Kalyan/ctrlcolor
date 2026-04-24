"""Colorization dataset with stroke input (5-channel: L + RGB strokes + Mask)."""

import torch
import random
from torch.utils.data import Dataset
from torchvision import transforms
from skimage.color import rgb2lab
from PIL import Image
import numpy as np
import pandas as pd
import cv2


class ColorizationStrokesDataset(Dataset):
    """
    Dataset for image colorization with user strokes.
    
    __getitem__ returns:
    - pixel_values: The target RGB image, normalized to [-1, 1].
    - control_image: 5-channel input (L + RGB strokes + Mask), normalized to [0, 1].
    - input_ids: The tokenized text prompt.
    """

    def __init__(
        self,
        csv_file: str,
        image_root: str,
        tokenizer,
        resolution: int = 512,
        uncond_drop_prob: float = 0.6,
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

        # Spatial transforms
        self.spatial_transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
        ])

        # Transform for target image
        self.target_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self) -> int:
        return len(self.data)

    def simulate_strokes(self, rgb_numpy: np.ndarray) -> tuple:
        """
        Simulate user strokes on the image.
        
        Returns:
            l_channel: (H, W) normalized [0, 1]
            stroke_rgb: (H, W, 3) normalized [0, 1], zero everywhere except strokes
            mask: (H, W) binary [0, 1], 1 where strokes are
        """
        H, W, _ = rgb_numpy.shape

        # 1. Extract L-channel
        lab = rgb2lab(rgb_numpy)
        l_channel = lab[:, :, 0] / 100.0  # [0, 1]

        # 2. Initialize stroke canvas and mask
        stroke_rgb = np.zeros_like(rgb_numpy, dtype=np.float32)
        mask = np.zeros((H, W), dtype=np.float32)

        # 3. Draw random strokes
        num_strokes = random.randint(1, 15)

        for _ in range(num_strokes):
            x1, y1 = random.randint(0, W - 1), random.randint(0, H - 1)
            color = rgb_numpy[y1, x1].astype(float) / 255.0  # [0, 1]

            thickness = random.randint(
                int(self.resolution * 0.01), int(self.resolution * 0.04)
            )
            max_len = self.resolution // 5
            x2 = x1 + random.randint(-max_len, max_len)
            y2 = y1 + random.randint(-max_len, max_len)

            # Draw on RGB canvas
            cv2.line(stroke_rgb, (x1, y1), (x2, y2), color.tolist(), thickness)
            # Draw on mask
            cv2.line(mask, (x1, y1), (x2, y2), 1.0, thickness)

        return l_channel, stroke_rgb, mask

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
        image_np = np.array(processed_image_pil)

        # Generate components
        l_np, stroke_rgb_np, mask_np = self.simulate_strokes(image_np)

        # Convert to tensors
        # 1. Target (Original RGB) [-1, 1]
        pixel_values = (torch.from_numpy(image_np).float() / 127.5) - 1.0
        pixel_values = pixel_values.permute(2, 0, 1)

        # 2. L-Channel (1, H, W) [0, 1]
        l_tensor = torch.from_numpy(l_np).unsqueeze(0).float()

        # 3. Colored Strokes (3, H, W) [0, 1]
        stroke_tensor = torch.from_numpy(stroke_rgb_np).permute(2, 0, 1).float()

        # 4. Mask (1, H, W) [0, 1]
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).float()

        # 5. Concatenate for ControlNet: (L + Strokes + Mask = 5 channels)
        control_input = torch.cat([l_tensor, stroke_tensor, mask_tensor], dim=0)

        # Tokenize text
        if not any(word in text.lower() for word in self.color_words):
            if random.random() < self.uncond_drop_prob:
                text = ""

        input_ids = self.tokenizer(
            text,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]

        return {
            "pixel_values": pixel_values,
            "control_image": control_input,  # Shape: (5, 512, 512)
            "input_ids": input_ids,
        }
