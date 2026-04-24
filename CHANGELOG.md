# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2024

### Added
- Initial project structure refactored from Jupyter notebooks
- Base colorization dataset (1-channel L-condition)
- Strokes dataset variant (5-channel with user strokes and masks)
- Deformable convolution module for adaptive spatial modeling
- Unified training script with support for multiple variants
- Accelerate integration for distributed multi-GPU training
- Checkpoint management and resuming functionality
- Configuration files and training scripts
- Comprehensive documentation and README

### Changed
- Extracted code from 3 separate Jupyter notebooks into modular Python package
- Consolidated duplicated dataset logic into reusable base classes
- Unified training logic across different model variants

### Dataset Variants
- `base`: 1-channel L-condition (basic colorization)
- `strokes`: 5-channel with RGB strokes and mask
- `deformable`: Optional deformable convolution layers for enhanced modeling
