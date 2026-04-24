"""Setup configuration for colornet project."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="controlnet-colorization",
    version="0.1.0",
    author="Your Name",
    description="ControlNet-based image colorization using diffusion models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "accelerate",
        "diffusers==0.27.2",
        "transformers",
        "torch",
        "torchvision",
        "scikit-image",
        "opencv-python-headless",
        "pillow",
        "pandas",
        "tqdm",
        "safetensors",
    ],
)
