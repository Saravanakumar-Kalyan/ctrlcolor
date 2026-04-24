# ControlNet Colorization

A modular, production-ready implementation of image colorization using ControlNet with Stable Diffusion. This project supports multiple training variants: basic L-channel conditioning, user stroke-guided colorization, and deformable convolution layers.

## Features

- **Multiple dataset variants**: Basic 1-channel L-condition, or 5-channel with user strokes and masks
- **Deformable convolutions**: Optional learnable spatial modeling in the U-Net decoder
- **Distributed training**: Built on Accelerate for multi-GPU support
- **Checkpoint management**: Resume training from any checkpoint
- **Modular architecture**: Easy to extend and customize

## Project Structure

```
controlnet-colorization/
├── config/                      # Configuration files
│   └── accelerate_config.yaml  # Multi-GPU training config
├── src/
│   ├── __init__.py
│   ├── train.py                # Main training script
│   ├── datasets/               # Dataset implementations
│   │   ├── base.py            # 1-channel L-condition dataset
│   │   └── strokes.py         # 5-channel strokes dataset
│   └── models/                 # Model components
│       └── deformable.py       # Deformable convolution layers
├── scripts/                     # Training scripts
│   ├── train_base.sh
│   ├── train_strokes.sh
│   └── train_deformable.sh
├── requirements.txt             # Python dependencies
├── setup.py                     # Package setup
└── README.md                    # This file
```

## Installation

1. **Clone or download the repository**
   ```bash
   cd ctrlcolor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Or install in development mode**
   ```bash
   pip install -e .
   ```

## HuggingFace Authentication

Since this project downloads pre-trained models from HuggingFace, you may need to authenticate, especially if accessing gated models or to avoid rate limiting.

### Option 1: Using HuggingFace CLI (Recommended)

1. **Create a token** at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   - Go to your HuggingFace account settings
   - Create a new token with "read" access
   - Copy the token

2. **Authenticate using the CLI**
   ```bash
   huggingface-cli login
   ```
   - Paste your token when prompted
   - Your credentials are saved locally

### Option 2: Using Environment Variable

Set the token as an environment variable before running training:

**On Linux/macOS:**
```bash
export HF_TOKEN="your_token_here"
accelerate launch --config_file config/accelerate_config.yaml src/train.py [args...]
```

**On Windows (PowerShell):**
```powershell
$env:HF_TOKEN="your_token_here"
accelerate launch --config_file config/accelerate_config.yaml src/train.py [args...]
```

**On Windows (Command Prompt):**
```cmd
set HF_TOKEN=your_token_here
accelerate launch --config_file config/accelerate_config.yaml src/train.py [args...]
```

### Why Authentication?

- Some models may have access restrictions
- Avoid rate limiting if downloading large models
- Ensure consistent model access across training runs

## Quick Start

### Basic Training (1-channel L-condition)

```bash
accelerate launch --config_file config/accelerate_config.yaml src/train.py \
  --model_id="nota-ai/bk-sdm-tiny" \
  --base_model_id="runway ml/stable-diffusion-v1-5" \
  --dataset_csv="path/to/dataset.csv" \
  --image_root="path/to/images/" \
  --output_dir="outputs/basic-colornet" \
  --dataset_variant="base"
```

### Strokes Training (5-channel with user strokes)

```bash
accelerate launch --config_file config/accelerate_config.yaml src/train.py \
  --model_id="nota-ai/bk-sdm-tiny" \
  --base_model_id="runwayml/stable-diffusion-v1-5" \
  --dataset_csv="path/to/dataset.csv" \
  --image_root="path/to/images/" \
  --output_dir="outputs/strokes-colornet" \
  --dataset_variant="strokes"
```

### Deformable Convolutions (Adaptive spatial modeling)

```bash
accelerate launch --config_file config/accelerate_config.yaml src/train.py \
  --model_id="nota-ai/bk-sdm-tiny" \
  --base_model_id="runwayml/stable-diffusion-v1-5" \
  --dataset_csv="path/to/dataset.csv" \
  --image_root="path/to/images/" \
  --output_dir="outputs/deformable-colornet" \
  --use_deformable_layers \
  --dataset_variant="base"
```

## Dataset Format

The CSV file should have the following columns:

- `filename`: Full or relative path to the image file
- `caption`: Text description of the image (used for text conditioning)

Example:
```
filename,caption
/path/to/image1.jpg,a red car in the street
/path/to/image2.jpg,a blue ocean under sunset
```

## Command-line Arguments

### Model Configuration

- `--model_id`: Base distilled model (default: `nota-ai/bk-sdm-tiny`)
- `--base_model_id`: Base model for VAE/tokenizer/text-encoder (default: `runwayml/stable-diffusion-v1-5`)

### Dataset Configuration

- `--dataset_csv`: Path to CSV file with image filenames and captions
- `--image_root`: Root directory containing images
- `--dataset_variant`: `base` (1-channel) or `strokes` (5-channel) [default: `base`]
- `--resolution`: Input resolution (default: 512)

### Training Configuration

- `--output_dir`: Output directory for checkpoints (default: `outputs/controlnet-colorization`)
- `--train_batch_size`: Batch size per device (default: 4)
- `--num_train_epochs`: Number of training epochs (default: 10)
- `--max_train_steps`: Total training steps (overrides num_train_epochs)
- `--learning_rate`: Learning rate (default: 1e-5)
- `--lr_scheduler`: Scheduler type: `linear`, `cosine`, `constant`, `constant_with_warmup` (default: `constant`)
- `--lr_warmup_steps`: Warmup steps (default: 500)
- `--mixed_precision`: `no`, `fp16`, `bf16` (default: `fp16`)
- `--checkpointing_steps`: Save checkpoint every N steps (default: 500)

### Model Variants

- `--use_deformable_layers`: Enable deformable convolution layers in U-Net decoder

### Resuming Training

- `--resume_from_model`: Path to checkpoint folder to resume from

## Training Variants Explained

### 1. Base (1-channel L-condition)
- Input: L-channel (brightness) from Lab color space
- Simplest and fastest to train
- Best for understanding model behavior
- **Dataset class**: `ColorizationDataset`

### 2. Strokes (5-channel with user guidance)
- Input: L-channel + RGB strokes + mask (5 channels total)
- Simulates user-guided colorization
- More complex but allows fine-grained control
- **Dataset class**: `ColorizationStrokesDataset`

### 3. Deformable Convolutions
- Replaces standard conv in U-Net decoder with learnable offset-based convolutions
- Allows adaptive spatial modeling
- Slightly slower but potentially higher quality
- Optional flag: `--use_deformable_layers`

## Multi-GPU Training

Edit `config/accelerate_config.yaml`:
- `num_processes`: Set to your number of GPUs (e.g., 2, 4, 8)
- `mixed_precision`: Choose `fp16` for faster training or `no` for full precision

Then launch with:
```bash
accelerate launch --config_file config/accelerate_config.yaml src/train.py [args...]
```

## Checkpointing and Resuming

Checkpoints are saved automatically every `--checkpointing_steps` steps. To resume:

```bash
accelerate launch --config_file config/accelerate_config.yaml src/train.py \
  ... [other args] \
  --resume_from_model="outputs/my-model/checkpoint-5000"
```

## Output Structure

After training, the `output_dir` will contain:

```
outputs/controlnet-colorization/
├── checkpoint-500/              # Intermediate checkpoints
├── checkpoint-1000/
├── ...
├── final_model/
│   ├── controlnet/              # Final ControlNet weights
│   └── unet/                    # Final U-Net weights (if using deformable layers)
└── logs/                        # TensorBoard logs
```

## Inference & Gradio Apps

After training, you can run interactive Gradio applications to colorize images.

### Basic Colorization App

Run the basic 1-channel L-condition colorization interface:

```bash
python scripts/app_base.py \
  --controlnet_path="outputs/controlnet-colorization/final_model/controlnet" \
  --base_model_id="runwayml/stable-diffusion-v1-5" \
  --device="cuda" \
  --resolution=512
```

**Features:**
- Upload a grayscale or color image
- Enter a descriptive prompt
- Adjust inference steps and guidance scale
- Get colorized output

### Stroke-Guided Colorization App

Run the interactive stroke-guided colorization (5-channel input):

```bash
python scripts/app_strokes.py \
  --controlnet_path="outputs/controlnet-colorization/final_model/controlnet" \
  --base_model_id="runwayml/stable-diffusion-v1-5" \
  --device="cuda" \
  --resolution=512
```

**Features:**
- Upload a base image
- Draw colored strokes on the canvas to guide colorization
- Specify regions with custom colors
- Text prompt for overall style control

### Deformable Convolution App

Run the advanced deformable convolution variant:

```bash
python scripts/app_deformable.py \
  --controlnet_path="outputs/controlnet-colorization/final_model" \
  --base_model_id="nota-ai/bk-sdm-tiny" \
  --device="cuda" \
  --resolution=512
```

**Features:**
- Better handling of complex color boundaries
- Improved quality for detailed images
- Learnable spatial offsets for adaptive convolutions

### App Command-line Arguments

All apps support these arguments:

- `--controlnet_path`: Path to trained ControlNet checkpoint (required)
- `--base_model_id`: Base model ID from HuggingFace (default: varies by app)
- `--device`: Device to run on: `cuda` or `cpu` (default: auto-detect)
- `--resolution`: Input resolution (default: 512)
- `--share`: Create a public share link for the app

### Example Usage

**Create a public share link:**
```bash
python scripts/app_base.py \
  --controlnet_path="outputs/my-model/final_model/controlnet" \
  --share
```

**Run on CPU (slower but no GPU needed):**
```bash
python scripts/app_base.py \
  --controlnet_path="outputs/my-model/final_model/controlnet" \
  --device="cpu"
```

## Troubleshooting

### Out of Memory
- Reduce `--train_batch_size`
- Use `--mixed_precision="fp16"` or `bf16`
- Reduce `--resolution` (try 256 or 384 first)

### Slow Training
- Ensure multi-GPU training is configured correctly in `accelerate_config.yaml`
- Check `num_processes` matches your GPU count
- Use mixed precision for faster computation

### No Improvement in Loss
- Increase `--learning_rate` (try 5e-5 or 1e-4)
- Check dataset quality and CSV format
- Verify image paths are correct

## Implementation Details

### Deformable Convolutions
The `PackedDeformConv2d` module learns 2D offsets for each kernel location, allowing the model to adaptively sample spatial regions. This is useful for learning complex color relationships in regions with soft boundaries.

Key features:
- Offset predictor: A separate conv layer predicts offset maps
- Weight surgery: Initializes with standard conv weights, new channels at zero
- L2 regularization: Penalizes large offsets during training

## References

- [Diffusers ControlNet Documentation](https://huggingface.co/docs/diffusers/using-diffusers/controlling_generation)
- [Stable Diffusion v1.5](https://huggingface.co/runwayml/stable-diffusion-v1-5)
- [BK-SDM Tiny (Distilled Model)](https://huggingface.co/nota-ai/bk-sdm-tiny)
- [Deformable Convolutional Networks](https://arxiv.org/abs/1703.06211)
