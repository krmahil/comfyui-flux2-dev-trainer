"""
ComfyUI Flux2 Dev - Custom nodes for Flux 2 Dev LoRA training and inference.

Nodes included:
- Flux2 Dev Auto-Caption Dataset: Auto-caption images from folder + trigger word
- Flux2 Dev Dataset Prep (Manual): Manual image-caption pair collection
- Flux2 Dev LoRA Trainer: Fine-tune LoRA adapters on Flux 2 Dev
- Flux2 Dev LoRA Loader: Load and apply LoRA weights to Flux models
- Flux2 Dev LoRA Generate: Generate images with Flux 2 Dev + LoRA

Designed to be extensible for future model support (Qwen Klein, etc.)
"""

__version__ = "0.1.0"

from .flux2_dev_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# For ComfyUI to detect
NODE_CLASS_MAPPINGS = NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
