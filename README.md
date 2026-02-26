# ComfyUI Flux2 Dev

A ComfyUI custom node for **Flux 2 Dev LoRA training and inference**. Train custom LoRA adapters on [Black Forest Labs FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) directly within ComfyUI.

Part of the **ShortCircuit** automotive design workflow.

> **Extensible Architecture**: Designed to support future model backends (Qwen Klein, etc.) with minimal changes.

## Features

- **Dataset Preparation**: Collect image-caption pairs directly in ComfyUI
- **LoRA Training**: Fine-tune LoRA adapters with configurable rank, alpha, learning rate
- **LoRA Loading**: Load trained LoRA weights with adjustable strength
- **Image Generation**: Generate with Flux 2 Dev + LoRA in one node
- **Mixed Precision**: BF16 training for memory efficiency
- **Safetensors Export**: Portable LoRA weights in safetensors format

## Nodes

### 1. Flux2 Dev Dataset Prep

Prepare training data by accumulating image-caption pairs into named datasets.

**Inputs:**
| Input | Type | Description |
|-------|------|-------------|
| `image` | IMAGE | Training image |
| `caption` | STRING | Image description with trigger word |
| `dataset_name` | STRING | Name for the dataset (default: "default") |
| `action` | ENUM | `add_sample`, `clear_dataset`, `show_info` |
| `resolution` | INT | Target resolution (256-2048, default: 1024) |

**Outputs:**
| Output | Type | Description |
|--------|------|-------------|
| `status` | STRING | Operation result |
| `sample_count` | INT | Number of samples in dataset |

### 2. Flux2 Dev LoRA Trainer

Fine-tune a LoRA adapter on the prepared dataset.

**Inputs:**
| Input | Type | Description |
|-------|------|-------------|
| `dataset_name` | STRING | Name of the prepared dataset |
| `lora_name` | STRING | Output name for the LoRA weights |
| `max_train_steps` | INT | Training steps (50-10000, default: 1000) |
| `learning_rate` | FLOAT | Learning rate (default: 1e-4) |
| `lora_rank` | INT | LoRA rank (1-128, default: 16) |
| `lora_alpha` | INT | LoRA alpha (1-128, default: 16) |
| `resolution` | INT | Training resolution (default: 1024) |
| `train_batch_size` | INT | Batch size (default: 1) |
| `gradient_accumulation_steps` | INT | Gradient accumulation (default: 1) |
| `seed` | INT | Random seed (default: 42) |
| `model_path` | STRING | Custom model path (optional) |

**Outputs:**
| Output | Type | Description |
|--------|------|-------------|
| `status` | STRING | Training report |
| `lora_path` | STRING | Path to saved LoRA weights |
| `steps_completed` | INT | Number of steps completed |

### 3. Flux2 Dev LoRA Loader

Load a trained LoRA adapter and apply it to the Flux model.

**Inputs:**
| Input | Type | Description |
|-------|------|-------------|
| `lora_name` | STRING | LoRA name or path to .safetensors |
| `lora_strength` | FLOAT | LoRA weight strength (0.0-2.0, default: 1.0) |
| `model_path` | STRING | Custom model path (optional) |

**Outputs:**
| Output | Type | Description |
|--------|------|-------------|
| `pipeline` | MODEL | Modified pipeline with LoRA |
| `status` | STRING | Load status |

### 4. Flux2 Dev LoRA Generate

Generate images using Flux 2 Dev with optional LoRA.

**Inputs:**
| Input | Type | Description |
|-------|------|-------------|
| `prompt` | STRING | Image description |
| `width` | INT | Output width (default: 1024) |
| `height` | INT | Output height (default: 1024) |
| `num_inference_steps` | INT | Denoising steps (default: 28) |
| `guidance_scale` | FLOAT | Classifier-free guidance (default: 3.5) |
| `pipeline` | MODEL | Optional: pipeline from LoRA Loader |
| `seed` | INT | Random seed (-1 for random) |
| `negative_prompt` | STRING | Optional negative prompt |
| `model_path` | STRING | Custom model path (optional) |

**Outputs:**
| Output | Type | Description |
|--------|------|-------------|
| `image` | IMAGE | Generated image |
| `generation_info` | STRING | Generation metadata |

## Example Workflows

### Train a LoRA from Scratch

```
┌─────────────┐     ┌────────────────────┐
│ Load Image  │────▶│ Flux2 Dev Dataset  │
│             │     │ Prep               │  (repeat for each training image)
└─────────────┘     │ caption: "a sks    │
                    │ car, red sports..."│
                    │ action: add_sample │
                    └────────────────────┘
                              │
                              ▼ (once all samples added)
                    ┌────────────────────┐
                    │ Flux2 Dev LoRA     │
                    │ Trainer            │
                    │ dataset: default   │
                    │ steps: 1000        │
                    │ rank: 16           │
                    └────────────────────┘
                              │
                              ▼ lora_path
                    ┌────────────────────┐     ┌──────────────┐
                    │ Flux2 Dev LoRA     │────▶│ Flux2 Dev    │────▶ IMAGE
                    │ Loader             │     │ LoRA Generate│
                    │ strength: 1.0      │     │ "a sks car"  │
                    └────────────────────┘     └──────────────┘
```

### Generate with Pre-Trained LoRA

```
┌───────────────────┐     ┌──────────────────┐
│ Flux2 Dev LoRA    │────▶│ Flux2 Dev LoRA   │────▶ IMAGE
│ Loader            │     │ Generate         │
│ lora: my_car_lora │     │ prompt: "a sks   │
│ strength: 0.8     │     │ car, futuristic" │
└───────────────────┘     └──────────────────┘
```

## Installation

### Prerequisites

1. **Python 3.10+**
2. **PyTorch >= 2.1.0** with CUDA support
3. **VRAM**: 24GB+ recommended for training, 12GB+ for inference

### Install the Node

1. Navigate to ComfyUI custom nodes:
   ```bash
   cd ComfyUI/custom_nodes/
   ```

2. Clone:
   ```bash
   git clone https://github.com/krmahil/comfyui-flux2-dev.git
   ```

3. Install dependencies:
   ```bash
   pip install -r comfyui-flux2-dev/requirements.txt
   ```

4. Restart ComfyUI

### Optional Dependencies

```bash
# 8-bit Adam optimizer (reduce VRAM usage)
pip install bitsandbytes>=0.41.0

# Memory-efficient attention
pip install xformers>=0.0.22

# Experiment tracking
pip install wandb>=0.16.0

# Prodigy optimizer (adaptive learning rate)
pip install prodigyopt>=1.0
```

## Training Tips

1. **Dataset Size**: 10-50 images is a good starting point for concept LoRAs
2. **Trigger Word**: Use a unique token like `sks` in all your captions
3. **Resolution**: Match training resolution to your target output resolution
4. **LoRA Rank**: Higher rank = more capacity but more VRAM. 16-32 is a sweet spot
5. **Learning Rate**: Start with 1e-4 and reduce if loss is unstable
6. **Steps**: ~100 steps per image is a reasonable baseline

## Directory Structure

```
comfyui-flux2-dev/
├── __init__.py              # Node registration
├── flux2_dev_node.py        # Node implementations
├── pyproject.toml           # ComfyUI registry config
├── setup.py                 # Package setup
├── requirements.txt         # Dependencies
├── .gitignore
├── LICENSE
├── README.md
├── models/                  # (gitignored) Local model cache
├── datasets/                # (gitignored) Training datasets
│   └── <dataset_name>/
│       ├── metadata.jsonl   # Image-caption pairs
│       └── *.png            # Training images
└── lora_outputs/            # (gitignored) Trained LoRA weights
    └── <lora_name>/
        ├── adapter_config.json
        ├── adapter_model.safetensors
        └── training_metadata.json
```

## Roadmap

- [x] Flux 2 Dev LoRA training
- [x] LoRA loading & inference
- [ ] Qwen Klein support
- [ ] S3 upload for trained LoRAs
- [ ] WandB experiment tracking integration
- [ ] Multi-GPU training support
- [ ] LoRA merging node
- [ ] Training progress preview images

## Requirements

- Python 3.10+
- PyTorch >= 2.1.0
- diffusers >= 0.30.0
- transformers >= 4.36.0
- peft >= 0.7.0
- accelerate >= 0.25.0
- safetensors >= 0.4.0
- Pillow >= 9.0.0
- NumPy >= 1.24.0

## License

MIT
