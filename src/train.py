"""Main training script for ControlNet colorization."""

import argparse
import logging
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from src.datasets.base import ColorizationDataset
from src.datasets.strokes import ColorizationStrokesDataset
from src.models.deformable import PackedDeformConv2d

logger = get_logger(__name__, log_level="INFO")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a ControlNet for colorization.")

    # Model arguments
    parser.add_argument(
        "--model_id",
        type=str,
        default="nota-ai/bk-sdm-tiny",
        help="The base distilled model (e.g., 'nota-ai/bk-sdm-tiny').",
    )
    parser.add_argument(
        "--base_model_id",
        type=str,
        default="runwayml/stable-diffusion-v1-5",
        help="The base model for VAE, Tokenizer, Text-Encoder.",
    )

    # Dataset arguments
    parser.add_argument(
        "--dataset_csv",
        type=str,
        required=True,
        help="Path to the dataset .csv file.",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        required=True,
        help="Path to the root directory of images.",
    )
    parser.add_argument(
        "--dataset_variant",
        type=str,
        choices=["base", "strokes"],
        default="base",
        help="Dataset variant: 'base' (1-channel L) or 'strokes' (5-channel with strokes).",
    )

    # Training arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/controlnet-colorization",
        help="The output directory where checkpoints will be written.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="The resolution for input images.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=4,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=10,
        help="Total number of training epochs to perform.",
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=15000,
        help="Total number of training steps. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        choices=["linear", "cosine", "constant", "constant_with_warmup"],
        help="The scheduler type to use.",
    )
    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=500,
        help="Number of steps for the warmup in the lr scheduler.",
    )

    # Model variant arguments
    parser.add_argument(
        "--use_deformable_layers",
        action="store_true",
        help="Replace U-Net decoder layers with deformable convolutions.",
    )

    # Misc arguments
    parser.add_argument(
        "--resume_from_model",
        type=str,
        default=None,
        help="Path to a checkpoint to resume training from.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="A seed for reproducible training.",
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        choices=["no", "fp16", "bf16"],
        default="fp16",
        help="Whether to use mixed precision.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help="Number of subprocesses to use for data loading.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help="TensorBoard log directory.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help="The integration to report results to.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help="Save a checkpoint of the model every X steps.",
    )

    args = parser.parse_args()
    return args


def replace_decoder_with_deformable(unet: UNet2DConditionModel) -> UNet2DConditionModel:
    """Replace U-Net decoder layers with deformable convolutions."""
    logger.info("Swapping U-Net Decoder layers with Deformable Convolutions...")

    for i, up_block in enumerate(unet.up_blocks):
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


def create_controlnet(unet: UNet2DConditionModel) -> ControlNetModel:
    """Create a ControlNet from a U-Net model."""
    logger.info("Creating ControlNet from U-Net...")

    # Patch config if needed
    config_dict = dict(unet.config)
    if config_dict.get("mid_block_type") is None:
        logger.info("Patching config 'mid_block_type' to 'UNetMidBlock2DCrossAttn'")
        config_dict["mid_block_type"] = "UNetMidBlock2DCrossAttn"

    # Filter config parameters for ControlNet initialization
    params = [
        'in_channels', 'flip_sin_to_cos', 'freq_shift', 'down_block_types',
        'only_cross_attention', 'block_out_channels', 'layers_per_block',
        'downsample_padding', 'mid_block_scale_factor', 'act_fn', 'norm_num_groups',
        'norm_eps', 'cross_attention_dim', 'transformer_layers_per_block',
        'encoder_hid_dim', 'encoder_hid_dim_type', 'attention_head_dim',
        'use_linear_projection', 'class_embed_type', 'addition_embed_type',
        'num_class_embeds', 'upcast_attention', 'resnet_time_scale_shift',
        'projection_class_embeddings_input_dim', 'addition_embed_type_num_heads'
    ]
    config_filtered = {k: config_dict[k] for k in params if k in config_dict}

    # Initialize ControlNet
    controlnet = ControlNetModel(**config_filtered)

    # Load U-Net weights
    logger.info("Loading U-Net weights into ControlNet...")
    unet_state_dict = unet.state_dict()
    controlnet.load_state_dict(unet_state_dict, strict=False)

    return controlnet


def setup_controlnet_input_layer(
    controlnet: ControlNetModel,
    in_channels: int,
    weight_dtype: torch.dtype,
) -> ControlNetModel:
    """Configure ControlNet input layer for the specified number of channels."""
    logger.info(f"Configuring ControlNet input layer for {in_channels} channels...")

    original_layer = controlnet.controlnet_cond_embedding.conv_in
    out_channels = original_layer.out_channels
    kernel_size = original_layer.kernel_size
    padding = (kernel_size[0] - 1) // 2

    new_layer = nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        padding=padding,
    )

    # Copy existing weights and initialize new ones
    with torch.no_grad():
        if original_layer.in_channels >= 1:
            new_layer.weight[:, 0:1, :, :] = original_layer.weight[:, 0:1, :, :]

        # Initialize new channels to small random values
        remaining_channels = in_channels - min(original_layer.in_channels, 1)
        if remaining_channels > 0:
            new_layer.weight[:, 1:, :, :] = 0.0

        new_layer.bias = original_layer.bias

    controlnet.controlnet_cond_embedding.conv_in = new_layer
    return controlnet


def main():
    """Main training function."""
    args = parse_args()

    # --- Setup Accelerator ---
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=logging_dir,
    )
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)

    # --- Setup Data Types ---
    weight_dtype = torch.float16
    if accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    elif accelerator.mixed_precision == "no":
        weight_dtype = torch.float32

    logger.info(f"Using weight dtype: {weight_dtype}")

    # --- Load Models ---
    logger.info("Loading models...")
    tokenizer = CLIPTokenizer.from_pretrained(
        args.base_model_id, subfolder="tokenizer"
    )
    text_encoder = CLIPTextModel.from_pretrained(
        args.base_model_id, subfolder="text_encoder", torch_dtype=weight_dtype
    )
    vae = AutoencoderKL.from_pretrained(args.base_model_id, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(
        args.model_id, subfolder="unet", torch_dtype=weight_dtype
    )
    noise_scheduler = DDPMScheduler.from_pretrained(
        args.base_model_id, subfolder="scheduler"
    )

    # --- Create and Configure ControlNet ---
    controlnet = create_controlnet(unet)

    # Configure input layer based on dataset variant
    in_channels = 5 if args.dataset_variant == "strokes" else 1
    controlnet = setup_controlnet_input_layer(controlnet, in_channels, weight_dtype)

    # --- Setup Deformable Layers (Optional) ---
    trainable_unet_params = []
    if args.use_deformable_layers:
        logger.info("Replacing U-Net decoder with deformable convolutions...")
        unet = replace_decoder_with_deformable(unet)

        # Collect trainable deformable parameters
        for name, module in unet.named_modules():
            if isinstance(module, PackedDeformConv2d):
                for param in module.parameters():
                    param.requires_grad = True
                    trainable_unet_params.append(param)

        logger.info(f"Unfrozen {len(trainable_unet_params)} deformable layer parameters.")

    # --- Freeze Models ---
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    logger.info("Freezing locked U-Net parameters...")
    for name, param in controlnet.named_parameters():
        if "controlnet_" not in name:
            param.requires_grad_(False)

    controlnet.train()

    # Log trainable parameters
    if accelerator.is_main_process:
        trainable_controlnet_params = sum(
            p.numel() for p in controlnet.parameters() if p.requires_grad
        )
        total_trainable = (
            trainable_controlnet_params + len(trainable_unet_params)
        )
        logger.info(f"ControlNet trainable parameters: {trainable_controlnet_params:,}")
        logger.info(f"Total trainable parameters: {total_trainable:,}")

    # --- Setup Dataset ---
    logger.info(f"Loading {args.dataset_variant} dataset...")
    if args.dataset_variant == "strokes":
        train_dataset = ColorizationStrokesDataset(
            csv_file=args.dataset_csv,
            image_root=args.image_root,
            tokenizer=tokenizer,
            resolution=args.resolution,
        )
    else:
        train_dataset = ColorizationDataset(
            csv_file=args.dataset_csv,
            image_root=args.image_root,
            tokenizer=tokenizer,
            resolution=args.resolution,
        )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
    )

    # --- Setup Optimizer ---
    params_to_optimize = list(controlnet.parameters()) + trainable_unet_params
    optimizer = torch.optim.AdamW(params_to_optimize, lr=args.learning_rate)

    # --- Setup LR Scheduler ---
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * len(train_dataloader)

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # --- Prepare with Accelerator ---
    logger.info("Preparing models with Accelerator...")
    if args.use_deformable_layers:
        controlnet, unet, optimizer, train_dataloader, lr_scheduler = (
            accelerator.prepare(
                controlnet, unet, optimizer, train_dataloader, lr_scheduler
            )
        )
    else:
        controlnet, optimizer, train_dataloader, lr_scheduler = (
            accelerator.prepare(
                controlnet, optimizer, train_dataloader, lr_scheduler
            )
        )

    # --- Resume from checkpoint ---
    first_epoch = 0
    global_step = 0

    if args.resume_from_model:
        logger.info(f"Resuming from checkpoint: {args.resume_from_model}")
        chk_path = Path(args.resume_from_model)

        # Try to load weights
        for weights_file in [
            chk_path / "model.safetensors",
            chk_path / "pytorch_model.bin",
        ]:
            if weights_file.exists():
                logger.info(f"Loading weights from {weights_file}...")
                if weights_file.suffix == ".safetensors":
                    from safetensors.torch import load_file
                    state_dict = load_file(weights_file)
                else:
                    state_dict = torch.load(weights_file, map_location="cpu")

                unwrapped_controlnet = accelerator.unwrap_model(controlnet)
                m, u = unwrapped_controlnet.load_state_dict(state_dict, strict=False)
                logger.info(f"Weights loaded. Missing: {len(m)}, Unexpected: {len(u)}")
                break

        # Extract global step from checkpoint name
        try:
            global_step = int(args.resume_from_model.split("-")[-1])
        except (IndexError, ValueError):
            pass

    # Move non-training models to device
    vae.to(accelerator.device, dtype=torch.float32)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    if not args.use_deformable_layers:
        unet.to(accelerator.device, dtype=weight_dtype)

    # --- Training Loop ---
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Batch size per device = {args.train_batch_size}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    progress_bar = tqdm(
        range(global_step, args.max_train_steps),
        disable=not accelerator.is_local_main_process,
    )
    progress_bar.set_description("Steps")

    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(controlnet):
                # Prepare latents
                with torch.no_grad():
                    pixel_values = batch["pixel_values"].to(
                        accelerator.device, dtype=torch.float32
                    )
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                    latents = latents.to(dtype=weight_dtype)

                # Sample noise and timesteps
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=latents.device,
                ).long()

                # Add noise to latents
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # Encode text
                with torch.no_grad():
                    encoder_hidden_states = text_encoder(
                        batch["input_ids"].to(accelerator.device)
                    )[0].to(dtype=weight_dtype)

                # Get control image
                control_image = batch["control_image"].to(
                    accelerator.device, dtype=weight_dtype
                )

                # Forward pass through ControlNet and U-Net
                down_block_res_samples, mid_block_res_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=control_image,
                    return_dict=False,
                )

                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                ).sample

                # Calculate loss
                loss = F.mse_loss(
                    model_pred.float(), noise.float(), reduction="mean"
                )

                # Add offset regularization for deformable layers
                if args.use_deformable_layers:
                    offset_loss = 0.0
                    for module in unet.modules():
                        if isinstance(module, PackedDeformConv2d):
                            offset_loss += torch.mean(module.offset_conv.weight**2)
                            if module.offset_conv.bias is not None:
                                offset_loss += torch.mean(
                                    module.offset_conv.bias**2
                                )
                    loss = loss + (1e-4 * offset_loss)

                # Backward pass
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Logging and checkpointing
            if accelerator.is_local_main_process:
                global_step += 1
                progress_bar.update(1)
                accelerator.log({"train_loss": loss.item()}, step=global_step)

                if global_step % args.checkpointing_steps == 0:
                    save_path = Path(args.output_dir) / f"checkpoint-{global_step}"
                    accelerator.save_state(save_path)
                    logger.info(f"Saved checkpoint to {save_path}")

                if global_step >= args.max_train_steps:
                    break

        if global_step >= args.max_train_steps:
            break

    # Save final model
    if accelerator.is_main_process:
        logger.info("Saving final model...")
        final_save_path = Path(args.output_dir) / "final_model"
        accelerator.unwrap_model(controlnet).save_pretrained(
            final_save_path / "controlnet"
        )
        if args.use_deformable_layers:
            accelerator.unwrap_model(unet).save_pretrained(
                final_save_path / "unet"
            )
        logger.info(f"Final model saved to {final_save_path}")

    accelerator.end_training()
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
