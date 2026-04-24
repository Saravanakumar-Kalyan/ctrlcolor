#!/bin/bash
# Training script for 5-channel strokes-based colorization

DATA_CSV="path/to/dataset.csv"
IMAGE_ROOT="path/to/images"
OUTPUT_DIR="outputs/strokes-colornet"
BATCH_SIZE=8
MAX_STEPS=75000

accelerate launch --config_file config/accelerate_config.yaml src/train.py \
  --model_id="nota-ai/bk-sdm-tiny" \
  --base_model_id="runwayml/stable-diffusion-v1-5" \
  --dataset_csv="$DATA_CSV" \
  --image_root="$IMAGE_ROOT" \
  --output_dir="$OUTPUT_DIR" \
  --dataset_variant="strokes" \
  --resolution=512 \
  --train_batch_size=$BATCH_SIZE \
  --learning_rate=1e-5 \
  --max_train_steps=$MAX_STEPS \
  --mixed_precision="fp16" \
  --checkpointing_steps=500
