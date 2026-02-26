"""
ComfyUI Flux2 Dev - LoRA Training & Inference Nodes

Provides nodes for:
1. Dataset preparation (image + caption pairs)
2. LoRA fine-tuning on Flux 2 Dev
3. LoRA weight loading
4. Image generation with Flux 2 Dev + LoRA

Architecture is modular to support future model backends (Qwen Klein, etc.)
"""

import os
import json
import time
import shutil
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

# Try to import torch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[Flux2Dev] PyTorch not available")

# Try to import diffusers / transformers / peft
try:
    import diffusers
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    print("[Flux2Dev] diffusers not available - install with: pip install diffusers>=0.30.0")

try:
    from peft import LoraConfig, get_peft_model
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("[Flux2Dev] peft not available - install with: pip install peft>=0.7.0")

try:
    from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False
    print("[Flux2Dev] safetensors not available - install with: pip install safetensors>=0.4.0")

# Florence-2 for auto-captioning
FLORENCE_AVAILABLE = False
try:
    from transformers import AutoProcessor, AutoModelForCausalLM
    FLORENCE_AVAILABLE = True
except ImportError:
    print("[Flux2Dev] transformers not available for auto-captioning - install with: pip install transformers>=4.36.0")


# ─── Constants ────────────────────────────────────────────────────────────────

BASE_DIR = Path(os.path.dirname(__file__))
DATASETS_DIR = BASE_DIR / "datasets"
LORA_OUTPUT_DIR = BASE_DIR / "lora_outputs"
MODELS_DIR = BASE_DIR / "models"

# Default Flux 2 Dev model identifier (HuggingFace)
DEFAULT_FLUX_MODEL = "black-forest-labs/FLUX.1-dev"

# Supported model backends (extensible for Qwen Klein, etc.)
SUPPORTED_BACKENDS = ["flux2-dev"]

# Default captioning model (Florence-2)
DEFAULT_CAPTION_MODEL = "microsoft/Florence-2-base"

# Supported image extensions for folder scanning
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}

# Default LoRA training config
DEFAULT_LORA_CONFIG = {
    "rank": 16,
    "alpha": 16,
    "target_modules": ["to_q", "to_k", "to_v", "to_out.0"],
    "dropout": 0.0,
    "learning_rate": 1e-4,
    "train_batch_size": 1,
    "max_train_steps": 1000,
    "gradient_accumulation_steps": 1,
    "mixed_precision": "bf16",
    "seed": 42,
    "resolution": 1024,
}


# ─── Utility Functions ────────────────────────────────────────────────────────

def ensure_dirs():
    """Create necessary directories if they don't exist."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    LORA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def tensor_to_pil(image_tensor):
    """Convert ComfyUI image tensor (B, H, W, C) to PIL Image."""
    if isinstance(image_tensor, torch.Tensor):
        if len(image_tensor.shape) == 4:
            img_np = image_tensor[0].cpu().numpy()
        else:
            img_np = image_tensor.cpu().numpy()
        img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
    else:
        img_np = np.array(image_tensor)
    return Image.fromarray(img_np)


def pil_to_tensor(pil_image):
    """Convert PIL Image to ComfyUI image tensor (B, H, W, C)."""
    img_np = np.array(pil_image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_np)
    if len(tensor.shape) == 2:
        tensor = tensor.unsqueeze(-1).repeat(1, 1, 3)
    if len(tensor.shape) == 3:
        tensor = tensor.unsqueeze(0)
    return tensor


def get_image_hash(img_np):
    """Generate a short hash for an image for deduplication."""
    return hashlib.md5(img_np.tobytes()).hexdigest()[:12]


# ─── Dataset Manager ─────────────────────────────────────────────────────────

class DatasetManager:
    """
    Manages training datasets: image-caption pairs stored on disk.
    Each dataset is a folder with images and a metadata.jsonl file.
    """

    def __init__(self, dataset_name="default"):
        ensure_dirs()
        self.dataset_name = dataset_name
        self.dataset_dir = DATASETS_DIR / dataset_name
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.dataset_dir / "metadata.jsonl"

    def add_sample(self, pil_image: Image.Image, caption: str, resolution: int = 1024) -> int:
        """Add an image-caption pair to the dataset. Returns sample count."""
        # Resize to target resolution (maintain aspect ratio, center crop)
        pil_image = self._resize_and_crop(pil_image, resolution)

        # Generate filename
        img_hash = get_image_hash(np.array(pil_image))
        timestamp = int(time.time() * 1000)
        filename = f"{timestamp}_{img_hash}.png"
        filepath = self.dataset_dir / filename

        # Save image
        pil_image.save(filepath, "PNG")

        # Append metadata
        entry = {
            "file_name": filename,
            "caption": caption,
            "resolution": resolution,
            "added_at": datetime.now().isoformat(),
        }
        with open(self.metadata_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        return self.get_sample_count()

    def get_sample_count(self) -> int:
        """Return number of samples in the dataset."""
        if not self.metadata_path.exists():
            return 0
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def get_all_samples(self) -> list:
        """Return all sample entries."""
        if not self.metadata_path.exists():
            return []
        samples = []
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        return samples

    def clear(self):
        """Remove all samples from the dataset."""
        if self.dataset_dir.exists():
            shutil.rmtree(self.dataset_dir)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

    def _resize_and_crop(self, img: Image.Image, target_size: int) -> Image.Image:
        """Resize image to target_size x target_size with center crop."""
        w, h = img.size
        scale = target_size / min(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

        # Center crop
        left = (new_w - target_size) // 2
        top = (new_h - target_size) // 2
        img = img.crop((left, top, left + target_size, top + target_size))
        return img


# ─── Node 1: Dataset Preparation ─────────────────────────────────────────────

class Flux2DevDatasetPrepNode:
    """
    Prepare training data for Flux 2 Dev LoRA fine-tuning.
    Accumulates image-caption pairs into a named dataset.
    """

    def __init__(self):
        self.dataset_manager = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "caption": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Describe the image. Use a trigger word for your concept, e.g., 'a photo of sks car'",
                }),
                "dataset_name": ("STRING", {
                    "default": "default",
                    "multiline": False,
                    "placeholder": "Dataset name (e.g., my_car_lora)",
                }),
                "action": (["add_sample", "clear_dataset", "show_info"],),
            },
            "optional": {
                "resolution": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 2048,
                    "step": 64,
                }),
            },
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("status", "sample_count")
    FUNCTION = "process"
    CATEGORY = "flux2dev/training"

    def process(self, image, caption, dataset_name, action, resolution=1024):
        if self.dataset_manager is None or self.dataset_manager.dataset_name != dataset_name:
            self.dataset_manager = DatasetManager(dataset_name)

        if action == "add_sample":
            if not caption or not caption.strip():
                return ("Error: Caption is required for each training image.", self.dataset_manager.get_sample_count())

            pil_image = tensor_to_pil(image)
            count = self.dataset_manager.add_sample(pil_image, caption.strip(), resolution)
            return (f"Sample added to dataset '{dataset_name}'. Caption: '{caption.strip()[:50]}...'", count)

        elif action == "clear_dataset":
            self.dataset_manager.clear()
            return (f"Dataset '{dataset_name}' cleared.", 0)

        elif action == "show_info":
            count = self.dataset_manager.get_sample_count()
            samples = self.dataset_manager.get_all_samples()
            if samples:
                captions_preview = "\n".join(
                    [f"  - {s['file_name']}: {s['caption'][:60]}..." for s in samples[:10]]
                )
                info = f"Dataset '{dataset_name}': {count} samples\n{captions_preview}"
                if count > 10:
                    info += f"\n  ... and {count - 10} more"
            else:
                info = f"Dataset '{dataset_name}' is empty."
            return (info, count)

        return ("Unknown action.", self.dataset_manager.get_sample_count())


# ─── Node 2: LoRA Trainer ────────────────────────────────────────────────────

class Flux2DevLoRATrainerNode:
    """
    Fine-tune a LoRA adapter on the Flux 2 Dev model using a prepared dataset.

    Supports:
    - Configurable LoRA rank, alpha, target modules
    - Mixed precision training (bf16)
    - Gradient accumulation
    - S3 upload of trained weights (optional)
    """

    def __init__(self):
        self.is_training = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dataset_name": ("STRING", {
                    "default": "default",
                    "multiline": False,
                    "placeholder": "Name of the prepared dataset",
                }),
                "lora_name": ("STRING", {
                    "default": "my_flux2_lora",
                    "multiline": False,
                    "placeholder": "Name for the output LoRA weights",
                }),
                "max_train_steps": ("INT", {
                    "default": 1000,
                    "min": 50,
                    "max": 10000,
                    "step": 50,
                }),
                "learning_rate": ("FLOAT", {
                    "default": 1e-4,
                    "min": 1e-6,
                    "max": 1e-2,
                    "step": 1e-6,
                }),
            },
            "optional": {
                "lora_rank": ("INT", {
                    "default": 16,
                    "min": 1,
                    "max": 128,
                    "step": 1,
                }),
                "lora_alpha": ("INT", {
                    "default": 16,
                    "min": 1,
                    "max": 128,
                    "step": 1,
                }),
                "resolution": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 2048,
                    "step": 64,
                }),
                "train_batch_size": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 8,
                    "step": 1,
                }),
                "gradient_accumulation_steps": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 16,
                    "step": 1,
                }),
                "seed": ("INT", {
                    "default": 42,
                    "min": 0,
                    "max": 2147483647,
                }),
                "model_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": f"Optional: custom model path (default: {DEFAULT_FLUX_MODEL})",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("status", "lora_path", "steps_completed")
    FUNCTION = "train"
    CATEGORY = "flux2dev/training"

    def train(self, dataset_name, lora_name, max_train_steps, learning_rate,
              lora_rank=16, lora_alpha=16, resolution=1024,
              train_batch_size=1, gradient_accumulation_steps=1,
              seed=42, model_path=""):
        """Execute LoRA training on the prepared dataset."""

        if self.is_training:
            return ("Error: Training already in progress.", "", 0)

        # ── Validate prerequisites ────────────────────────────────────────
        if not TORCH_AVAILABLE:
            return ("Error: PyTorch not available.", "", 0)
        if not DIFFUSERS_AVAILABLE:
            return ("Error: diffusers not installed. Run: pip install diffusers>=0.30.0", "", 0)
        if not PEFT_AVAILABLE:
            return ("Error: peft not installed. Run: pip install peft>=0.7.0", "", 0)

        # ── Validate dataset ──────────────────────────────────────────────
        dataset_mgr = DatasetManager(dataset_name)
        sample_count = dataset_mgr.get_sample_count()
        if sample_count == 0:
            return ("Error: Dataset is empty. Use 'Flux2 Dev Dataset Prep' node to add samples first.", "", 0)

        self.is_training = True
        ensure_dirs()

        try:
            from diffusers import FluxPipeline, FluxTransformer2DModel
            from diffusers.optimization import get_scheduler
            from torch.utils.data import Dataset, DataLoader
            import torch.nn.functional as F

            start_time = time.time()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

            print(f"[Flux2Dev] Starting LoRA training on device: {device}, dtype: {dtype}")
            print(f"[Flux2Dev] Dataset: {dataset_name} ({sample_count} samples)")
            print(f"[Flux2Dev] LoRA config: rank={lora_rank}, alpha={lora_alpha}")
            print(f"[Flux2Dev] Training: steps={max_train_steps}, lr={learning_rate}, batch={train_batch_size}")

            # ── Load model ────────────────────────────────────────────────
            flux_model_id = model_path if model_path.strip() else DEFAULT_FLUX_MODEL
            print(f"[Flux2Dev] Loading pipeline: {flux_model_id}")

            pipe = FluxPipeline.from_pretrained(
                flux_model_id,
                torch_dtype=dtype,
            )

            # Move text encoders to device
            pipe.text_encoder.to(device)
            pipe.text_encoder_2.to(device)

            # Get the transformer (denoiser) for LoRA
            transformer = pipe.transformer.to(device)

            # ── Configure LoRA ────────────────────────────────────────────
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=DEFAULT_LORA_CONFIG["target_modules"],
                lora_dropout=DEFAULT_LORA_CONFIG["dropout"],
            )

            transformer = get_peft_model(transformer, lora_config)
            trainable_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in transformer.parameters())
            print(f"[Flux2Dev] Trainable: {trainable_params:,} / {total_params:,} params "
                  f"({100 * trainable_params / total_params:.2f}%)")

            # ── Prepare dataset ───────────────────────────────────────────
            class TrainDataset(Dataset):
                def __init__(self, dataset_mgr, pipe, resolution):
                    self.samples = dataset_mgr.get_all_samples()
                    self.dataset_dir = dataset_mgr.dataset_dir
                    self.pipe = pipe
                    self.resolution = resolution

                def __len__(self):
                    return len(self.samples)

                def __getitem__(self, idx):
                    sample = self.samples[idx]
                    img_path = self.dataset_dir / sample["file_name"]
                    image = Image.open(img_path).convert("RGB")
                    image = image.resize((self.resolution, self.resolution), Image.LANCZOS)

                    # Normalize to [-1, 1] for VAE
                    img_tensor = torch.from_numpy(np.array(image)).float() / 127.5 - 1.0
                    img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW

                    return {
                        "pixel_values": img_tensor,
                        "caption": sample["caption"],
                    }

            train_dataset = TrainDataset(dataset_mgr, pipe, resolution)
            train_dataloader = DataLoader(
                train_dataset,
                batch_size=train_batch_size,
                shuffle=True,
                num_workers=0,
            )

            # ── Setup optimizer & scheduler ───────────────────────────────
            optimizer = torch.optim.AdamW(
                transformer.parameters(),
                lr=learning_rate,
                weight_decay=1e-2,
            )

            lr_scheduler = get_scheduler(
                "cosine",
                optimizer=optimizer,
                num_warmup_steps=min(100, max_train_steps // 10),
                num_training_steps=max_train_steps,
            )

            # ── Training loop ─────────────────────────────────────────────
            if seed is not None:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

            transformer.train()
            vae = pipe.vae.to(device)
            vae.eval()

            global_step = 0
            loss_history = []

            print(f"[Flux2Dev] Beginning training loop...")

            while global_step < max_train_steps:
                for batch in train_dataloader:
                    if global_step >= max_train_steps:
                        break

                    pixel_values = batch["pixel_values"].to(device, dtype=dtype)
                    captions = batch["caption"]

                    # Encode images with VAE
                    with torch.no_grad():
                        latents = vae.encode(pixel_values).latent_dist.sample()
                        latents = latents * vae.config.scaling_factor

                    # Encode text
                    with torch.no_grad():
                        text_inputs = pipe.tokenizer(
                            captions,
                            padding="max_length",
                            max_length=pipe.tokenizer.model_max_length,
                            truncation=True,
                            return_tensors="pt",
                        ).to(device)
                        text_embeddings = pipe.text_encoder(**text_inputs)[0]

                        text_inputs_2 = pipe.tokenizer_2(
                            captions,
                            padding="max_length",
                            max_length=pipe.tokenizer_2.model_max_length if hasattr(pipe.tokenizer_2, 'model_max_length') else 256,
                            truncation=True,
                            return_tensors="pt",
                        ).to(device)
                        pooled_text_embeddings = pipe.text_encoder_2(**text_inputs_2)[0]

                    # Sample noise and timesteps
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(
                        0, pipe.scheduler.config.num_train_timesteps,
                        (latents.shape[0],), device=device
                    ).long()

                    # Add noise to latents (forward diffusion)
                    noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)

                    # Predict the noise residual
                    model_pred = transformer(
                        hidden_states=noisy_latents,
                        timestep=timesteps,
                        encoder_hidden_states=text_embeddings,
                        pooled_projections=pooled_text_embeddings,
                        return_dict=False,
                    )[0]

                    # Compute loss
                    loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                    loss = loss / gradient_accumulation_steps
                    loss.backward()

                    if (global_step + 1) % gradient_accumulation_steps == 0:
                        torch.nn.utils.clip_grad_norm_(transformer.parameters(), 1.0)
                        optimizer.step()
                        lr_scheduler.step()
                        optimizer.zero_grad()

                    loss_value = loss.item() * gradient_accumulation_steps
                    loss_history.append(loss_value)

                    if global_step % 50 == 0:
                        print(f"[Flux2Dev] Step {global_step}/{max_train_steps} | "
                              f"Loss: {loss_value:.4f} | LR: {lr_scheduler.get_last_lr()[0]:.2e}")

                    global_step += 1

            # ── Save LoRA weights ─────────────────────────────────────────
            lora_output_path = LORA_OUTPUT_DIR / lora_name
            lora_output_path.mkdir(parents=True, exist_ok=True)

            # Save PEFT adapter
            transformer.save_pretrained(str(lora_output_path))

            # Also save as safetensors for easy loading
            if SAFETENSORS_AVAILABLE:
                lora_state_dict = {}
                for name, param in transformer.named_parameters():
                    if param.requires_grad:
                        lora_state_dict[name] = param.data.cpu()
                safetensors_path = lora_output_path / f"{lora_name}.safetensors"
                save_safetensors(lora_state_dict, str(safetensors_path))

            # Save training metadata
            duration = time.time() - start_time
            training_meta = {
                "lora_name": lora_name,
                "base_model": flux_model_id,
                "backend": "flux2-dev",
                "dataset": dataset_name,
                "samples": sample_count,
                "steps": max_train_steps,
                "learning_rate": learning_rate,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "resolution": resolution,
                "batch_size": train_batch_size,
                "gradient_accumulation": gradient_accumulation_steps,
                "seed": seed,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "final_loss": loss_history[-1] if loss_history else None,
                "avg_loss_last_100": np.mean(loss_history[-100:]) if loss_history else None,
                "duration_seconds": duration,
                "trained_at": datetime.now().isoformat(),
                "device": device,
                "dtype": str(dtype),
            }
            with open(lora_output_path / "training_metadata.json", "w") as f:
                json.dump(training_meta, f, indent=2)

            # Cleanup
            del transformer, vae, pipe, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            status = (
                f"Training complete!\n"
                f"  LoRA: {lora_name}\n"
                f"  Steps: {max_train_steps} | Samples: {sample_count}\n"
                f"  Final Loss: {loss_history[-1]:.4f}\n"
                f"  Duration: {duration:.1f}s\n"
                f"  Saved to: {lora_output_path}"
            )
            return (status, str(lora_output_path), global_step)

        except Exception as e:
            import traceback
            error_msg = f"Training failed: {str(e)}\n{traceback.format_exc()}"
            print(f"[Flux2Dev] {error_msg}")
            return (error_msg, "", 0)

        finally:
            self.is_training = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ─── Node 3: LoRA Loader ─────────────────────────────────────────────────────

class Flux2DevLoRALoaderNode:
    """
    Load a trained LoRA adapter and apply it to a Flux 2 Dev model.
    Supports loading from local path or safetensors file.
    """

    def __init__(self):
        self.pipe = None
        self.current_lora = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_name": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "LoRA name or path to .safetensors file",
                }),
                "lora_strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                }),
            },
            "optional": {
                "model_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": f"Optional: custom model path (default: {DEFAULT_FLUX_MODEL})",
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("pipeline", "status")
    FUNCTION = "load_lora"
    CATEGORY = "flux2dev/lora"

    def load_lora(self, lora_name, lora_strength=1.0, model_path=""):
        """Load a LoRA adapter and return the modified pipeline."""

        if not TORCH_AVAILABLE or not DIFFUSERS_AVAILABLE:
            return (None, "Error: PyTorch and diffusers are required.")

        try:
            from diffusers import FluxPipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

            flux_model_id = model_path if model_path.strip() else DEFAULT_FLUX_MODEL

            # Resolve LoRA path
            lora_path = self._resolve_lora_path(lora_name)
            if lora_path is None:
                return (None, f"Error: LoRA '{lora_name}' not found. "
                             f"Searched in: {LORA_OUTPUT_DIR}")

            # Load base pipeline (reuse if already loaded)
            if self.pipe is None:
                print(f"[Flux2Dev] Loading base pipeline: {flux_model_id}")
                self.pipe = FluxPipeline.from_pretrained(
                    flux_model_id,
                    torch_dtype=dtype,
                )
                self.pipe.to(device)

            # Load LoRA weights
            print(f"[Flux2Dev] Loading LoRA: {lora_path} (strength={lora_strength})")

            if str(lora_path).endswith(".safetensors"):
                self.pipe.load_lora_weights(
                    str(lora_path.parent),
                    weight_name=lora_path.name,
                    adapter_name=lora_name,
                )
            else:
                # Load from PEFT adapter directory
                self.pipe.load_lora_weights(
                    str(lora_path),
                    adapter_name=lora_name,
                )

            # Set LoRA strength
            self.pipe.set_adapters([lora_name], adapter_weights=[lora_strength])
            self.current_lora = lora_name

            # Load training metadata if available
            meta_path = lora_path / "training_metadata.json" if lora_path.is_dir() else lora_path.parent / "training_metadata.json"
            meta_info = ""
            if meta_path.exists():
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                meta_info = (f"\n  Base: {meta.get('base_model', 'unknown')}"
                            f"\n  Rank: {meta.get('lora_rank', '?')}"
                            f"\n  Steps: {meta.get('steps', '?')}"
                            f"\n  Final Loss: {meta.get('final_loss', '?')}")

            status = f"LoRA loaded: {lora_name} (strength={lora_strength}){meta_info}"
            return (self.pipe, status)

        except Exception as e:
            import traceback
            return (None, f"Error loading LoRA: {str(e)}\n{traceback.format_exc()}")

    def _resolve_lora_path(self, lora_name: str) -> Path:
        """Find the LoRA weights on disk."""
        # Check if it's already an absolute path
        if os.path.exists(lora_name):
            return Path(lora_name)

        # Check in lora_outputs directory
        candidate = LORA_OUTPUT_DIR / lora_name
        if candidate.exists():
            return candidate

        # Check for safetensors file directly
        safetensors_candidate = LORA_OUTPUT_DIR / lora_name / f"{lora_name}.safetensors"
        if safetensors_candidate.exists():
            return safetensors_candidate

        # Check models directory
        models_candidate = MODELS_DIR / lora_name
        if models_candidate.exists():
            return models_candidate

        return None


# ─── Node 4: Generate with LoRA ──────────────────────────────────────────────

class Flux2DevLoRAGenerateNode:
    """
    Generate images using Flux 2 Dev with an optionally loaded LoRA adapter.
    Can accept a pipeline from the LoRA Loader node, or load its own.
    """

    def __init__(self):
        self.pipe = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Describe the image. Include your trigger word if using a LoRA.",
                }),
                "width": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 2048,
                    "step": 64,
                }),
                "height": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 2048,
                    "step": 64,
                }),
                "num_inference_steps": ("INT", {
                    "default": 28,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                }),
                "guidance_scale": ("FLOAT", {
                    "default": 3.5,
                    "min": 0.0,
                    "max": 20.0,
                    "step": 0.5,
                }),
            },
            "optional": {
                "pipeline": ("MODEL",),
                "seed": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 2147483647,
                }),
                "negative_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Optional negative prompt",
                }),
                "model_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": f"Optional: custom model path (default: {DEFAULT_FLUX_MODEL})",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "generation_info")
    FUNCTION = "generate"
    CATEGORY = "flux2dev/generate"

    def generate(self, prompt, width, height, num_inference_steps, guidance_scale,
                 pipeline=None, seed=-1, negative_prompt="", model_path=""):
        """Generate an image using Flux 2 Dev with optional LoRA."""

        if not TORCH_AVAILABLE or not DIFFUSERS_AVAILABLE:
            # Return a blank image with error
            blank = torch.zeros((1, height, width, 3), dtype=torch.float32)
            return (blank, "Error: PyTorch and diffusers are required.")

        try:
            from diffusers import FluxPipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

            # Use provided pipeline or load our own
            if pipeline is not None:
                pipe = pipeline
            else:
                flux_model_id = model_path if model_path.strip() else DEFAULT_FLUX_MODEL
                if self.pipe is None:
                    print(f"[Flux2Dev] Loading pipeline: {flux_model_id}")
                    self.pipe = FluxPipeline.from_pretrained(
                        flux_model_id,
                        torch_dtype=dtype,
                    )
                    self.pipe.to(device)
                pipe = self.pipe

            # Setup generator for reproducibility
            generator = None
            actual_seed = seed
            if seed == -1:
                actual_seed = torch.randint(0, 2147483647, (1,)).item()
            generator = torch.Generator(device=device).manual_seed(actual_seed)

            print(f"[Flux2Dev] Generating: {width}x{height}, steps={num_inference_steps}, "
                  f"cfg={guidance_scale}, seed={actual_seed}")

            # Generate
            start_time = time.time()
            result = pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            duration = time.time() - start_time

            # Convert to ComfyUI tensor format
            pil_image = result.images[0]
            output_tensor = pil_to_tensor(pil_image)

            gen_info = (
                f"Prompt: {prompt[:100]}...\n"
                f"Size: {width}x{height}\n"
                f"Steps: {num_inference_steps} | CFG: {guidance_scale}\n"
                f"Seed: {actual_seed}\n"
                f"Duration: {duration:.1f}s"
            )

            return (output_tensor, gen_info)

        except Exception as e:
            import traceback
            blank = torch.zeros((1, height, width, 3), dtype=torch.float32)
            return (blank, f"Error: {str(e)}\n{traceback.format_exc()}")


# ─── Node 5: Auto-Caption Dataset from Folder ────────────────────────────────

class Flux2DevAutoCaptionDatasetNode:
    """
    Automatically build a training dataset from a folder of images.
    Uses Florence-2 to generate captions, then prepends the trigger keyword.

    Usage: Just provide a folder path and trigger word. Everything else is automatic.

    Example:
        folder_path: C:/my_training_images/
        trigger_word: sks
        -> caption: "sks, a red sports car parked on a city street at sunset"
    """

    def __init__(self):
        self.caption_model = None
        self.caption_processor = None
        self._caption_model_id = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Path to folder containing training images",
                }),
                "trigger_word": ("STRING", {
                    "default": "sks",
                    "multiline": False,
                    "placeholder": "Unique trigger word (e.g., sks, ohwx, xyz)",
                }),
                "dataset_name": ("STRING", {
                    "default": "default",
                    "multiline": False,
                    "placeholder": "Name for the output dataset",
                }),
            },
            "optional": {
                "resolution": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 2048,
                    "step": 64,
                }),
                "caption_model": ("STRING", {
                    "default": DEFAULT_CAPTION_MODEL,
                    "multiline": False,
                    "placeholder": "HuggingFace captioning model ID",
                }),
                "caption_detail": (["brief", "detailed", "more_detailed"],),
                "prefix_mode": (["trigger_comma", "trigger_space", "no_trigger"],),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "STRING")
    RETURN_NAMES = ("status", "sample_count", "captions_preview")
    FUNCTION = "build_dataset"
    CATEGORY = "flux2dev/training"

    def _load_caption_model(self, model_id: str):
        """Load Florence-2 model for captioning."""
        if not FLORENCE_AVAILABLE:
            raise RuntimeError(
                "transformers not installed. Run: pip install transformers>=4.36.0"
            )
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for auto-captioning.")

        # Reuse if already loaded with same model
        if self.caption_model is not None and self._caption_model_id == model_id:
            return

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        print(f"[Flux2Dev] Loading caption model: {model_id}")
        self.caption_processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.caption_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
        self.caption_model.eval()
        self._caption_model_id = model_id
        print(f"[Flux2Dev] Caption model loaded on {device}")

    def _caption_image(self, pil_image: Image.Image, detail_level: str = "detailed") -> str:
        """Generate a caption for a single image using Florence-2."""
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Florence-2 task prompts
        task_map = {
            "brief": "<CAPTION>",
            "detailed": "<DETAILED_CAPTION>",
            "more_detailed": "<MORE_DETAILED_CAPTION>",
        }
        task_prompt = task_map.get(detail_level, "<DETAILED_CAPTION>")

        # Ensure RGB
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        inputs = self.caption_processor(
            text=task_prompt, images=pil_image, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            generated_ids = self.caption_model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=256,
                num_beams=3,
                do_sample=False,
            )

        generated_text = self.caption_processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )[0]

        # Parse Florence-2 output
        parsed = self.caption_processor.post_process_generation(
            generated_text, task=task_prompt, image_size=pil_image.size
        )

        # Extract caption string from parsed output
        if isinstance(parsed, dict):
            caption = parsed.get(task_prompt, generated_text)
        else:
            caption = str(parsed)

        # Clean up the caption
        caption = caption.strip()
        if caption.startswith('"') and caption.endswith('"'):
            caption = caption[1:-1]

        return caption

    def _scan_folder(self, folder_path: str) -> list:
        """Scan folder for image files. Returns sorted list of paths."""
        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        if not folder.is_dir():
            raise NotADirectoryError(f"Not a directory: {folder_path}")

        image_files = []
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                image_files.append(f)

        return image_files

    def build_dataset(self, folder_path, trigger_word, dataset_name,
                      resolution=1024, caption_model=DEFAULT_CAPTION_MODEL,
                      caption_detail="detailed", prefix_mode="trigger_comma"):
        """Scan folder, auto-caption all images, build training dataset."""

        if not folder_path or not folder_path.strip():
            return ("Error: folder_path is required.", 0, "")

        if not trigger_word or not trigger_word.strip():
            return ("Error: trigger_word is required.", 0, "")

        trigger_word = trigger_word.strip()

        # ── Scan folder for images ────────────────────────────────────────
        try:
            image_files = self._scan_folder(folder_path)
        except (FileNotFoundError, NotADirectoryError) as e:
            return (f"Error: {str(e)}", 0, "")

        if not image_files:
            return (f"Error: No images found in '{folder_path}'. "
                    f"Supported: {', '.join(IMAGE_EXTENSIONS)}", 0, "")

        print(f"[Flux2Dev] Found {len(image_files)} images in {folder_path}")

        # ── Load captioning model ─────────────────────────────────────────
        try:
            self._load_caption_model(caption_model)
        except Exception as e:
            return (f"Error loading caption model: {str(e)}", 0, "")

        # ── Process each image ────────────────────────────────────────────
        dataset_mgr = DatasetManager(dataset_name)
        dataset_mgr.clear()  # Start fresh for this folder

        captions_log = []
        errors = []

        for idx, img_path in enumerate(image_files):
            try:
                print(f"[Flux2Dev] Captioning [{idx+1}/{len(image_files)}]: {img_path.name}")

                # Open image
                pil_image = Image.open(img_path).convert("RGB")

                # Auto-caption
                raw_caption = self._caption_image(pil_image, caption_detail)

                # Prepend trigger word
                if prefix_mode == "trigger_comma":
                    full_caption = f"{trigger_word}, {raw_caption}"
                elif prefix_mode == "trigger_space":
                    full_caption = f"{trigger_word} {raw_caption}"
                else:  # no_trigger
                    full_caption = raw_caption

                # Add to dataset
                dataset_mgr.add_sample(pil_image, full_caption, resolution)
                captions_log.append(f"{img_path.name}: {full_caption}")

                print(f"[Flux2Dev]   -> {full_caption[:80]}...")

            except Exception as e:
                error_msg = f"{img_path.name}: {str(e)}"
                errors.append(error_msg)
                print(f"[Flux2Dev]   ERROR: {error_msg}")

        # ── Build result ──────────────────────────────────────────────────
        count = dataset_mgr.get_sample_count()

        # Captions preview
        preview_lines = []
        for c in captions_log[:20]:
            preview_lines.append(f"  {c[:100]}")
        if len(captions_log) > 20:
            preview_lines.append(f"  ... and {len(captions_log) - 20} more")
        captions_preview = "\n".join(preview_lines)

        # Status
        status_parts = [
            f"Dataset '{dataset_name}' built successfully!",
            f"  Images processed: {len(captions_log)}/{len(image_files)}",
            f"  Trigger word: '{trigger_word}'",
            f"  Caption detail: {caption_detail}",
            f"  Resolution: {resolution}x{resolution}",
        ]
        if errors:
            status_parts.append(f"  Errors: {len(errors)}")
            for err in errors[:5]:
                status_parts.append(f"    - {err}")
        status = "\n".join(status_parts)

        # Cleanup caption model from GPU to free VRAM for training
        if self.caption_model is not None and torch.cuda.is_available():
            self.caption_model.cpu()
            torch.cuda.empty_cache()
            print("[Flux2Dev] Caption model moved to CPU to free VRAM")

        return (status, count, captions_preview)


# ─── Node Registration ───────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "Flux2DevDatasetPrep": Flux2DevDatasetPrepNode,
    "Flux2DevAutoCaptionDataset": Flux2DevAutoCaptionDatasetNode,
    "Flux2DevLoRATrainer": Flux2DevLoRATrainerNode,
    "Flux2DevLoRALoader": Flux2DevLoRALoaderNode,
    "Flux2DevLoRAGenerate": Flux2DevLoRAGenerateNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Flux2DevDatasetPrep": "Flux2 Dev Dataset Prep (Manual)",
    "Flux2DevAutoCaptionDataset": "Flux2 Dev Auto-Caption Dataset",
    "Flux2DevLoRATrainer": "Flux2 Dev LoRA Trainer",
    "Flux2DevLoRALoader": "Flux2 Dev LoRA Loader",
    "Flux2DevLoRAGenerate": "Flux2 Dev LoRA Generate",
}
