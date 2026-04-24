#!/usr/bin/env python3
"""Gradio app for ControlNet colorization with user stroke guidance (5-channel input)."""

import argparse
import logging
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from src.inference import load_controlnet_pipeline, process_strokes_canvas

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Gradio app for stroke-guided ControlNet colorization"
    )
    parser.add_argument(
        "--controlnet_path",
        type=str,
        required=True,
        help="Path to the trained ControlNet checkpoint (strokes variant)",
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
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        load_status = f"🔴 Failed to load model: {e}"
        pipeline = None

    def inference(canvas, prompt, num_steps, guidance):
        if pipeline is None or canvas is None or canvas.get("background") is None:
            return Image.new("RGB", (512, 512), color="red")

        try:
            # Process canvas to 5-channel input
            control_input = process_strokes_canvas(
                canvas, args.resolution, args.device
            )

            if not prompt:
                prompt = ""

            print(f"Prompt: {prompt}")

            # Run inference
            with torch.inference_mode():
                output_pil = pipeline(
                    prompt,
                    image=control_input,
                    num_inference_steps=int(num_steps),
                    guidance_scale=float(guidance),
                ).images[0]

            return output_pil
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return Image.new("RGB", (512, 512), color="red")

    # Build Gradio interface
    with gr.Blocks(title="ControlNet Colorization - Strokes", theme=gr.themes.Soft()) as app:
        gr.Markdown("# 🎨 ControlNet Colorization with Strokes")
        gr.Markdown(f"**Status:** {load_status}")
        gr.Markdown(
            """
            Upload a base image and draw colored strokes to guide the colorization.
            The model will use your strokes as control signals to generate appropriately colored regions.
            
            **How to use:**
            1. Upload an image as the background
            2. Use the brush tool to draw colored strokes
            3. Enter a descriptive prompt
            4. Click 'Generate Colorization'
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                canvas = gr.ImageEditor(
                    type="pil",
                    image_mode="RGB",
                    crop_size=(512, 512),
                    label="Base Image & Strokes",
                    brush=gr.Brush(
                        colors=[
                            "#FF0000",  # Red
                            "#00FF00",  # Green
                            "#0000FF",  # Blue
                            "#FFFF00",  # Yellow
                            "#FF00FF",  # Magenta
                            "#00FFFF",  # Cyan
                            "#FFFFFF",  # White
                            "#000000",  # Black
                        ]
                    ),
                )
                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the desired colorization (e.g., 'a vibrant red apple on a green table')...",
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
                btn = gr.Button("🎨 Generate Colorization", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_image = gr.Image(
                    type="pil",
                    label="Colorized Output",
                    height=512,
                )

        btn.click(
            fn=inference,
            inputs=[canvas, prompt, num_steps, guidance],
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
