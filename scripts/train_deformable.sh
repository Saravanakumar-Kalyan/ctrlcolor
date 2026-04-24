#!/bin/bash
# Training script for deformable convolution-based colorization

DATA_CSV="path/to/dataset.csv"
IMAGE_ROOT="path/to/images"
OUTPUT_DIR="outputs/deformable-colornet"
BATCH_SIZE=8
MAX_STEPS=75000
RESUME_FROM=""  # Optional: set to checkpoint path to resume

CMD="accelerate launch --config_file config/accelerate_config.yaml src/train.py \
  --model_id='nota-ai/bk-sdm-tiny' \
  --base_model_id='runwayml/stable-diffusion-v1-5' \
  --dataset_csv='$DATA_CSV' \
  --image_root='$IMAGE_ROOT' \
  --output_dir='$OUTPUT_DIR' \
  --dataset_variant='base' \
  --use_deformable_layers \
  --resolution=512 \
  --train_batch_size=$BATCH_SIZE \
  --learning_rate=1e-5 \
  --max_train_steps=$MAX_STEPS \
  --mixed_precision='fp16' \
  --checkpointing_steps=1000"

if [ -n "$RESUME_FROM" ]; then
  CMD="$CMD --resume_from_model='$RESUME_FROM'"
fi

eval $CMD
