# ComfyUI Flux2 Dev - LoRA Training & Inference

Custom ComfyUI nodes for **Flux 2 Dev** LoRA training and inference. Auto-caption your images, train a LoRA, and generate — all inside ComfyUI.

## Features

- **Auto-Captioning**: Just provide a folder of images + trigger word. Florence-2 generates captions automatically.
- **LoRA Training**: Fine-tune LoRA adapters on Flux 2 Dev with configurable rank, alpha, learning rate, and steps.
- **LoRA Loading**: Load trained LoRA weights with adjustable strength.
- **Image Generation**: Generate images using Flux 2 Dev with optional LoRA adapters.

## Nodes

| Node | Category | Description |
|------|----------|-------------|
| **Flux2 Dev Auto-Caption Dataset** | `flux2dev/training` | Auto-caption images from a folder using Florence-2 + trigger word |
| **Flux2 Dev Dataset Prep (Manual)** | `flux2dev/training` | Manually add image-caption pairs one at a time |
| **Flux2 Dev LoRA Trainer** | `flux2dev/training` | Fine-tune LoRA on your captioned dataset |
| **Flux2 Dev LoRA Loader** | `flux2dev/lora` | Load trained LoRA weights into Flux 2 Dev |
| **Flux2 Dev LoRA Generate** | `flux2dev/generate` | Generate images with Flux 2 Dev + optional LoRA |

## Quick Start

### 1. Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/your-username/comfyui-flux2-dev.git
cd comfyui-flux2-dev
pip install -r requirements.txt
```

### 2. Prepare Training Images

Place 10-50 high-quality images of your subject in a folder (e.g., `C:/my_training_images/`).

### 3. Run the Workflow

Import one of the sample workflows from the `workflows/` folder:

| Workflow | File | Description |
|----------|------|-------------|
| **Complete Pipeline** | `flux2_complete_pipeline.json` | End-to-end: auto-caption → train → load → generate |
| **Training Only** | `flux2_lora_training.json` | Auto-caption images and train a LoRA |
| **Inference Only** | `flux2_lora_inference.json` | Load a trained LoRA and generate images |

### 4. Configure

In the **Auto-Caption Dataset** node:
- `folder_path`: Path to your image folder
- `trigger_word`: Unique trigger word (e.g., `sks`, `ohwx`)
- `dataset_name`: Name for the dataset

In the **LoRA Trainer** node:
- `dataset_name`: Same name as above
- `lora_name`: Name for the output LoRA weights
- `max_train_steps`: 500-2000 (more steps = more learning)
- `learning_rate`: `1e-4` (default), `5e-5` for subtle changes

### 5. Generate

In the **LoRA Generate** node:
- Include your trigger word in the prompt: `"a photo of sks car, racing on a track"`
- Adjust LoRA strength: `0.7-1.0` usually works best

## Sample Workflows

### Training Pipeline
```
[Auto-Caption Dataset] → [LoRA Trainer]
  folder_path: C:/images/    dataset_name: my_data
  trigger_word: sks           lora_name: my_lora
  caption_detail: detailed    steps: 1000
```

### Inference Pipeline
```
[LoRA Loader] → [LoRA Generate] → [Preview/Save]
  lora_name: my_lora    prompt: "sks car on highway"
  strength: 1.0         width: 1024, height: 1024
```

## Auto-Captioning Options

| Option | Values | Description |
|--------|--------|-------------|
| `caption_detail` | `brief`, `detailed`, `more_detailed` | Level of caption detail |
| `prefix_mode` | `trigger_comma`, `trigger_space`, `no_trigger` | How trigger word is prepended |
| `caption_model` | `microsoft/Florence-2-base` | VLM model for captioning |

**Example captions generated:**
- Brief: `"sks, a red car"`
- Detailed: `"sks, a red sports car parked on a city street at sunset"`
- More Detailed: `"sks, a sleek red sports car with chrome wheels parked along a cobblestone city street during golden hour, with warm sunlight reflecting off the polished hood"`

## Training Tips

- **Images**: 10-50 high-quality, consistent subject. More is not always better.
- **Resolution**: Match training resolution to generation resolution (default: 1024).
- **Steps**: 500 for quick test, 1000-2000 for production quality.
- **Learning Rate**: `1e-4` (aggressive), `5e-5` (conservative), `1e-5` (very subtle).
- **LoRA Rank**: 16 (default), 32 for more capacity, 4-8 for lightweight.
- **Trigger Word**: Use unique, rare tokens like `sks`, `ohwx`, `xyz123`.
- **VRAM**: Auto-captioning uses ~1GB, training uses ~16-24GB.

## Directory Structure

```
comfyui-flux2-dev/
├── __init__.py              # ComfyUI node registration
├── flux2_dev_node.py        # Node implementations
├── pyproject.toml           # ComfyUI Registry config
├── setup.py                 # Package setup
├── requirements.txt         # Dependencies
├── .gitignore
├── LICENSE                  # MIT
├── workflows/               # Sample ComfyUI workflows
│   ├── flux2_complete_pipeline.json
│   ├── flux2_lora_training.json
│   └── flux2_lora_inference.json
├── test/
│   └── test_nodes.py        # Unit tests (186 assertions)
├── datasets/                # Training datasets (auto-created)
├── lora_outputs/            # Trained LoRA weights (auto-created)
└── models/                  # Cached models (auto-created)
```

## Requirements

### Core
- Python 3.10+
- PyTorch 2.0+ (with CUDA for GPU training)
- diffusers >= 0.30.0
- transformers >= 4.36.0
- peft >= 0.7.0
- safetensors >= 0.4.0

### Auto-Captioning
- transformers (for Florence-2)
- ~1GB VRAM for captioning

### Training
- GPU with 16-24GB VRAM recommended
- bitsandbytes (optional, for 8-bit optimizers)

## Roadmap

- [x] Auto-captioning with Florence-2
- [x] LoRA training on Flux 2 Dev
- [x] LoRA loading and inference
- [x] Sample ComfyUI workflows
- [ ] Multi-GPU training support
- [ ] WandB integration for training metrics
- [ ] S3 upload for trained weights
- [ ] DreamBooth training mode
- [ ] ControlNet integration

## License

MIT License - see [LICENSE](LICENSE) for details.
