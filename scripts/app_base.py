#!/usr/bin/env python3
"""Gradio app for basic ControlNet colorization (1-channel L input)."""

import argparse
import logging
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from src.inference import colorize_with_controlnet, load_controlnet_pipeline

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Gradio app for ControlNet-based image colorization"
    )
    parser.add_argument(
        "--controlnet_path",
        type=str,
        required=True,
        help="Path to the trained ControlNet checkpoint",
    )
    parser.add_argument(
        "--base_model_id",
        type=str,
        default="runwayml/stable-diffusion-v1-5",
        help="Base model ID for loading VAE/tokenizer/text-encoder",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Input resolution",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public share link",
    )
    args = parser.parse_args()

    # Verify checkpoint exists
    controlnet_path = Path(args.controlnet_path)
    if not controlnet_path.exists():
        logger.error(f"ControlNet path not found: {controlnet_path}")
        return

    # Load models
    try:
        logger.info("Loading models...")
        pipeline = load_controlnet_pipeline(
            str(controlnet_path),
            args.base_model_id,
            args.device,
            use_deformable=False,
        )
        load_status = "🟢 ControlNet Model loaded successfully"
        colorize_fn = colorize_with_controlnet
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        load_status = f"🔴 Failed to load model: {e}"
        colorize_fn = lambda *args: Image.new("RGB", (512, 512), color="red")
        pipeline = None

    # Inference wrapper
    def inference(input_image, prompt, num_steps, guidance):
        if pipeline is None:
            return Image.new("RGB", (512, 512), color="red")
        return colorize_with_controlnet(
            input_image,
            pipeline,
            prompt,
            int(num_steps),
            float(guidance),
            args.resolution,
            args.device,
        )

    # Build Gradio interface
    with gr.Blocks(title="ControlNet Colorization - Basic", theme=gr.themes.Soft()) as app:
        gr.Markdown("# 🎨 ControlNet Colorization (Basic)")
        gr.Markdown(f"**Status:** {load_status}")
        gr.Markdown(
            "Upload a grayscale or color image and provide a text prompt to guide the colorization."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    type="pil",
                    label="Input Image",
                    height=512,
                )
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="A high-resolution photo with vibrant colors...",
                )
                num_steps = gr.Slider(
                    minimum=10,
                    maximum=50,
                    value=20,
                    step=1,
                    label="Inference Steps",
                )
                guidance = gr.Slider(
                    minimum=0.0,
                    maximum=20.0,
                    value=2.5,
                    step=0.1,
                    label="Guidance Scale (CFG)",
                )
                btn = gr.Button("🎨 Colorize", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_image = gr.Image(
                    type="pil",
                    label="Colorized Output",
                    height=512,
                )

        btn.click(
            fn=inference,
            inputs=[input_image, prompt, num_steps, guidance],
            outputs=output_image,
        )

    app.launch(share=args.share, debug=False)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    main()
