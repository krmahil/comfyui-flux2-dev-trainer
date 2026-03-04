"""
ComfyUI Flux2 Dev - LoRA Training & Inference Nodes

Follows the proven ComfyUI-FluxTrainer architecture:
- Multi-node composable pipeline  
- Uses Kohya's training infrastructure
- Integrates with ComfyUI's folder_paths and model management
- Passes trainer objects via custom types between nodes

Pipeline: AutoCaption -> InitTraining -> TrainLoop -> TrainSave
"""

import os
import json
import time
import shutil
import hashlib
import sys
import subprocess
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[Flux2Dev] PyTorch not available")

# ComfyUI integration
try:
    import folder_paths
    import comfy.model_management as mm
    import comfy.utils
    COMFY_AVAILABLE = True
except ImportError:
    COMFY_AVAILABLE = False
    print("[Flux2Dev] Running outside ComfyUI")

# Florence-2 for auto-captioning
FLORENCE_AVAILABLE = False
try:
    from transformers import AutoProcessor, AutoModelForCausalLM
    FLORENCE_AVAILABLE = True
except ImportError:
    print("[Flux2Dev] transformers not available for auto-captioning - install with: pip install transformers>=4.36.0")

# Try to import diffusers for inference
try:
    import diffusers
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    print("[Flux2Dev] diffusers not available - install with: pip install diffusers>=0.30.0")

try:
    from safetensors.torch import load_file as load_safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False


# ─── Constants ────────────────────────────────────────────────────────────────

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = BASE_DIR / "datasets"
LORA_OUTPUT_DIR = BASE_DIR / "lora_outputs"
MODELS_DIR = BASE_DIR / "models"

# Default Flux model
DEFAULT_FLUX_MODEL = "black-forest-labs/FLUX.2-dev"

# Supported backends
SUPPORTED_BACKENDS = ["flux2-dev"]

# Default captioning model
DEFAULT_CAPTION_MODEL = "microsoft/Florence-2-base"

# Supported image extensions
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
        pil_image = self._resize_and_crop(pil_image, resolution)

        img_hash = get_image_hash(np.array(pil_image))
        timestamp = int(time.time() * 1000)
        filename = f"{timestamp}_{img_hash}.png"
        filepath = self.dataset_dir / filename

        pil_image.save(filepath, "PNG")

        # Also save caption as .txt file (Kohya format)
        txt_path = filepath.with_suffix(".txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(caption)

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
        if not self.metadata_path.exists():
            return 0
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def get_all_samples(self) -> list:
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
        if self.dataset_dir.exists():
            shutil.rmtree(self.dataset_dir)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

    def _resize_and_crop(self, img: Image.Image, target_size: int) -> Image.Image:
        w, h = img.size
        scale = target_size / min(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        left = (new_w - target_size) // 2
        top = (new_h - target_size) // 2
        img = img.crop((left, top, left + target_size, top + target_size))
        return img


# ─── Node 1: Dataset Preparation (Manual) ────────────────────────────────────

class Flux2DevDatasetPrepNode:
    """
    Manually prepare training data for Flux 2 Dev LoRA fine-tuning.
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
                    "placeholder": "Describe the image. Use a trigger word, e.g., 'a photo of sks car'",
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
    OUTPUT_NODE = True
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


# ─── Node 2: Auto-Caption Dataset ────────────────────────────────────────────

class Flux2DevAutoCaptionDatasetNode:
    """
    Scans a folder of images, auto-captions using Florence-2,
    and builds a training dataset with trigger word prepended.
    """

    def __init__(self):
        self.caption_model = None
        self.caption_processor = None
        self.current_model_id = None
        self.model_type = "florence2"  # default

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Path to folder of training images",
                }),
                "trigger_word": ("STRING", {
                    "default": "sks",
                    "multiline": False,
                    "placeholder": "Trigger word (e.g., sks)",
                }),
                "dataset_name": ("STRING", {
                    "default": "default",
                    "multiline": False,
                    "placeholder": "Name for the dataset",
                }),
            },
            "optional": {
                "resolution": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 2048,
                    "step": 64,
                }),
                "caption_model": ([
                    "microsoft/Florence-2-base",
                    "microsoft/Florence-2-large",
                    "microsoft/Florence-2-base-ft",
                    "microsoft/Florence-2-large-ft",
                    "Salesforce/blip2-opt-2.7b",
                    "Salesforce/blip2-opt-6.7b",
                    "THUDM/cogvlm2-llama3-chat-19B",
                    "Qwen/Qwen2-VL-2B-Instruct",
                    "Qwen/Qwen2-VL-7B-Instruct",
                    "llava-hf/llava-v1.6-mistral-7b-hf",
                    "custom",
                ], {
                    "default": "microsoft/Florence-2-base",
                    "tooltip": "Vision model for auto-captioning. Florence-2 is fast & reliable. BLIP-2/CogVLM/Qwen2-VL/LLaVA produce richer descriptions.",
                }),
                "custom_caption_model": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "HuggingFace model ID (only used when caption_model='custom')",
                }),
                "caption_detail": (["brief", "detailed", "more_detailed"],),
                "prefix_mode": (["trigger_comma", "trigger_space", "no_trigger"],),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "STRING", "STRING")
    RETURN_NAMES = ("status", "sample_count", "captions_preview", "dataset_name")
    FUNCTION = "build_dataset"
    OUTPUT_NODE = True
    CATEGORY = "flux2dev/training"

    def _detect_model_type(self, model_id: str) -> str:
        """Detect model family from model ID."""
        model_id_lower = model_id.lower()
        if "florence" in model_id_lower:
            return "florence2"
        elif "blip2" in model_id_lower or "blip-2" in model_id_lower:
            return "blip2"
        elif "cogvlm" in model_id_lower:
            return "cogvlm"
        elif "qwen2-vl" in model_id_lower or "qwen2_vl" in model_id_lower:
            return "qwen2vl"
        elif "llava" in model_id_lower:
            return "llava"
        else:
            # Default: try as generic AutoModelForCausalLM
            return "generic"

    def _load_caption_model(self, model_id: str):
        """Load vision/language model for captioning. Supports Florence-2, BLIP-2, CogVLM, Qwen2-VL, LLaVA."""
        if not FLORENCE_AVAILABLE:
            raise RuntimeError("transformers library not installed. Run: pip install transformers>=4.36.0")

        if self.caption_model is not None and self.current_model_id == model_id:
            return

        self.model_type = self._detect_model_type(model_id)
        print(f"[Flux2Dev] Loading caption model: {model_id} (type: {self.model_type})")

        import transformers

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        if self.model_type == "florence2":
            # Florence-2: use existing proven loading pattern
            from huggingface_hub import snapshot_download
            model_name = model_id.rsplit('/', 1)[-1]
            cache_dir = os.path.join(str(BASE_DIR), "models", "LLM", model_name)
            if not os.path.exists(cache_dir):
                print(f"[Flux2Dev] Downloading {model_id} to {cache_dir}")
                snapshot_download(repo_id=model_id, local_dir=cache_dir, local_dir_use_symlinks=False)
            model_path = cache_dir

            from unittest.mock import patch as mock_patch
            from transformers.dynamic_module_utils import get_imports

            def fixed_get_imports(filename):
                imports = get_imports(filename)
                if "flash_attn" in imports:
                    imports.remove("flash_attn")
                return imports

            print(f"[Flux2Dev] Florence2 using eager attention (transformers {transformers.__version__})")

            if transformers.__version__ < '4.51.0':
                with mock_patch("transformers.dynamic_module_utils.get_imports", fixed_get_imports):
                    self.caption_model = AutoModelForCausalLM.from_pretrained(
                        model_path, attn_implementation="eager",
                        torch_dtype=dtype, trust_remote_code=True,
                    ).to(device)
            else:
                try:
                    florence2_path = os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "..", "comfyui-florence2"
                    )
                    if os.path.exists(os.path.join(florence2_path, "modeling_florence2.py")):
                        import importlib.util
                        spec = importlib.util.spec_from_file_location(
                            "modeling_florence2",
                            os.path.join(florence2_path, "modeling_florence2.py")
                        )
                        florence2_module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(florence2_module)
                        self.caption_model = florence2_module.Florence2ForConditionalGeneration.from_pretrained(
                            model_path, attn_implementation="eager", torch_dtype=dtype,
                        ).to(device)
                    else:
                        raise FileNotFoundError("comfyui-florence2 not found")
                except Exception as fallback_err:
                    print(f"[Flux2Dev] Fallback loading: {fallback_err}")
                    with mock_patch("transformers.dynamic_module_utils.get_imports", fixed_get_imports):
                        self.caption_model = AutoModelForCausalLM.from_pretrained(
                            model_path, attn_implementation="eager",
                            torch_dtype=dtype, trust_remote_code=True,
                        ).to(device)

            self.caption_processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        elif self.model_type == "blip2":
            from transformers import Blip2Processor, Blip2ForConditionalGeneration
            print(f"[Flux2Dev] Loading BLIP-2 model: {model_id}")
            self.caption_processor = Blip2Processor.from_pretrained(model_id)
            self.caption_model = Blip2ForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=dtype,
            ).to(device)

        elif self.model_type in ("qwen2vl", "llava", "cogvlm", "generic"):
            # Chat-based VLMs: load with AutoModel + AutoProcessor
            print(f"[Flux2Dev] Loading VLM model: {model_id}")
            self.caption_processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self.caption_model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=dtype, trust_remote_code=True,
            ).to(device)

        self.current_model_id = model_id
        print(f"[Flux2Dev] Caption model loaded on {device} ({self.model_type})")

    def _caption_image(self, pil_image: Image.Image, detail: str = "detailed") -> str:
        """Generate a caption for an image. Dispatches to the correct model family."""

        if self.model_type == "florence2":
            return self._caption_florence2(pil_image, detail)
        elif self.model_type == "blip2":
            return self._caption_blip2(pil_image, detail)
        else:
            return self._caption_vlm(pil_image, detail)

    def _caption_florence2(self, pil_image: Image.Image, detail: str) -> str:
        """Caption using Florence-2."""
        task_map = {
            "brief": "<CAPTION>",
            "detailed": "<DETAILED_CAPTION>",
            "more_detailed": "<MORE_DETAILED_CAPTION>",
        }
        task_prompt = task_map.get(detail, "<DETAILED_CAPTION>")

        device = next(self.caption_model.parameters()).device
        dtype = next(self.caption_model.parameters()).dtype

        inputs = self.caption_processor(
            text=task_prompt, images=pil_image,
            return_tensors="pt", do_rescale=False,
        ).to(dtype).to(device)

        generated_ids = self.caption_model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256, num_beams=3,
            do_sample=False, use_cache=False,
        )

        result = self.caption_processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.caption_processor.post_process_generation(result, task=task_prompt, image_size=pil_image.size)

        if isinstance(parsed, dict):
            caption = parsed.get(task_prompt, str(parsed))
        else:
            caption = str(parsed)
        return caption.strip()

    def _caption_blip2(self, pil_image: Image.Image, detail: str) -> str:
        """Caption using BLIP-2."""
        device = next(self.caption_model.parameters()).device

        prompt_map = {
            "brief": "Describe this image briefly.",
            "detailed": "Describe this image in detail.",
            "more_detailed": "Provide a very detailed and comprehensive description of this image, including all objects, colors, textures, and spatial relationships.",
        }
        prompt = prompt_map.get(detail, prompt_map["detailed"])

        inputs = self.caption_processor(images=pil_image, text=prompt, return_tensors="pt").to(device)

        generated_ids = self.caption_model.generate(
            **inputs, max_new_tokens=256, num_beams=3,
        )
        caption = self.caption_processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        return caption

    def _caption_vlm(self, pil_image: Image.Image, detail: str) -> str:
        """Caption using chat-based VLMs (Qwen2-VL, LLaVA, CogVLM, etc.)."""
        device = next(self.caption_model.parameters()).device

        prompt_map = {
            "brief": "Describe this image in one sentence.",
            "detailed": "Describe this image in detail, including all visible objects, their colors, positions, and the overall scene.",
            "more_detailed": "Provide an extremely detailed description of this image. Include every visible object, texture, color, lighting, spatial relationships, and atmosphere. Be as comprehensive as possible.",
        }
        prompt = prompt_map.get(detail, prompt_map["detailed"])

        try:
            # Try chat template format (Qwen2-VL, LLaVA, etc.)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ]}]
            text = self.caption_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.caption_processor(text=[text], images=[pil_image], return_tensors="pt", padding=True).to(device)
        except Exception:
            # Fallback: simple processor call
            inputs = self.caption_processor(images=pil_image, text=prompt, return_tensors="pt").to(device)

        generated_ids = self.caption_model.generate(
            **inputs, max_new_tokens=256, do_sample=False,
        )
        # Decode only the generated tokens (not the prompt)
        if hasattr(inputs, 'input_ids'):
            generated_ids = generated_ids[:, inputs.input_ids.shape[-1]:]
        caption = self.caption_processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        return caption

    def _scan_folder(self, folder_path: str) -> list:
        """Scan folder for image files."""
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
                      custom_caption_model="",
                      caption_detail="detailed", prefix_mode="trigger_comma"):
        """Scan folder, auto-caption all images, build training dataset."""

        # Handle custom model selection
        if caption_model == "custom" and custom_caption_model.strip():
            caption_model = custom_caption_model.strip()
        elif caption_model == "custom":
            return ("Error: Select a custom_caption_model or choose a built-in model.", 0, "", "")

        print(f"[Flux2Dev] === AUTO-CAPTION STARTED ===")
        print(f"[Flux2Dev] folder={folder_path}, trigger={trigger_word}, dataset={dataset_name}")
        print(f"[Flux2Dev] Caption model: {caption_model}")

        if not folder_path or not folder_path.strip():
            print("[Flux2Dev] ERROR: folder_path is required")
            return ("Error: folder_path is required.", 0, "", "")

        if not trigger_word or not trigger_word.strip():
            print("[Flux2Dev] ERROR: trigger_word is required")
            return ("Error: trigger_word is required.", 0, "", "")

        trigger_word = trigger_word.strip()

        # ── Scan folder for images ────────────────────────────────────────
        try:
            image_files = self._scan_folder(folder_path)
        except (FileNotFoundError, NotADirectoryError) as e:
            print(f"[Flux2Dev] ERROR: {str(e)}")
            return (f"Error: {str(e)}", 0, "", "")

        if not image_files:
            msg = f"Error: No images found in '{folder_path}'. Supported: {', '.join(IMAGE_EXTENSIONS)}"
            print(f"[Flux2Dev] {msg}")
            return (msg, 0, "", "")

        print(f"[Flux2Dev] Found {len(image_files)} images in {folder_path}")

        # ── Load captioning model ─────────────────────────────────────────
        try:
            self._load_caption_model(caption_model)
        except Exception as e:
            import traceback
            print(f"[Flux2Dev] ERROR loading caption model: {str(e)}")
            print(f"[Flux2Dev] {traceback.format_exc()}")
            return (f"Error loading caption model: {str(e)}", 0, "", "")

        # ── Process each image ────────────────────────────────────────────
        dataset_mgr = DatasetManager(dataset_name)
        dataset_mgr.clear()  # Start fresh for this folder

        captions_log = []
        errors = []

        for idx, img_path in enumerate(image_files):
            try:
                print(f"[Flux2Dev] Captioning [{idx+1}/{len(image_files)}]: {img_path.name}")

                pil_image = Image.open(img_path).convert("RGB")
                raw_caption = self._caption_image(pil_image, caption_detail)

                if prefix_mode == "trigger_comma":
                    full_caption = f"{trigger_word}, {raw_caption}"
                elif prefix_mode == "trigger_space":
                    full_caption = f"{trigger_word} {raw_caption}"
                else:
                    full_caption = raw_caption

                dataset_mgr.add_sample(pil_image, full_caption, resolution)
                captions_log.append(f"{img_path.name}: {full_caption}")

                print(f"[Flux2Dev]   -> {full_caption[:80]}...")

            except Exception as e:
                error_msg = f"{img_path.name}: {str(e)}"
                errors.append(error_msg)
                print(f"[Flux2Dev]   ERROR: {error_msg}")

        # ── Build result ──────────────────────────────────────────────────
        count = dataset_mgr.get_sample_count()

        preview_lines = []
        for c in captions_log[:20]:
            preview_lines.append(f"  {c[:100]}")
        if len(captions_log) > 20:
            preview_lines.append(f"  ... and {len(captions_log) - 20} more")
        captions_preview = "\n".join(preview_lines)

        status_parts = [
            f"Dataset '{dataset_name}' built successfully!",
            f"  Images processed: {len(captions_log)}/{len(image_files)}",
            f"  Trigger word: '{trigger_word}'",
            f"  Caption detail: {caption_detail}",
            f"  Resolution: {resolution}x{resolution}",
            f"  Dataset path: {dataset_mgr.dataset_dir}",
        ]
        if errors:
            status_parts.append(f"  Errors: {len(errors)}")
            for err in errors[:5]:
                status_parts.append(f"    - {err}")
        status = "\n".join(status_parts)

        # Cleanup caption model from GPU to free VRAM for training
        if self.caption_model is not None and TORCH_AVAILABLE and torch.cuda.is_available():
            self.caption_model.cpu()
            torch.cuda.empty_cache()
            print("[Flux2Dev] Caption model moved to CPU to free VRAM")

        print(f"[Flux2Dev] AutoCaption COMPLETE: {len(captions_log)}/{len(image_files)} images, dataset='{dataset_name}'")
        return (status, count, captions_preview, dataset_name)


# ─── Node 3: LoRA Trainer ────────────────────────────────────────────────────

class Flux2DevLoRATrainerNode:
    """
    Fine-tune a LoRA adapter on the Flux 2 Dev model using a prepared dataset.
    Uses diffusers + peft for training (standalone, no Kohya dependency).
    """

    def __init__(self):
        self.is_training = False

    @classmethod
    def INPUT_TYPES(cls):
        # Get available models from ComfyUI's model folders
        unet_list = []
        vae_list = []
        clip_list = []
        text_encoder_list = []

        if COMFY_AVAILABLE:
            try:
                unet_list = folder_paths.get_filename_list("unet") + folder_paths.get_filename_list("diffusion_models")
            except:
                unet_list = []
            try:
                vae_list = folder_paths.get_filename_list("vae")
            except:
                vae_list = []
            try:
                clip_list = folder_paths.get_filename_list("clip")
            except:
                clip_list = []
            try:
                text_encoder_list = folder_paths.get_filename_list("text_encoders")
            except:
                text_encoder_list = []

        return {
            "required": {
                "transformer": (unet_list, {"tooltip": "Flux2 Dev transformer model (from models/unet or models/diffusion_models)"}),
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
                "dataset_name_in": ("STRING", {
                    "forceInput": True,
                }),
                "vae": (["auto"] + vae_list, {"default": "auto", "tooltip": "VAE model (auto = download from HF)"}),
                "clip_l": (["auto"] + clip_list, {"default": "auto", "tooltip": "CLIP-L model (auto = download from HF)"}),
                "t5": (["auto"] + clip_list + text_encoder_list, {"default": "auto", "tooltip": "T5 text encoder (auto = download from HF)"}),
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
                "fp8_base": ("BOOLEAN", {"default": True, "tooltip": "Use fp8 for base model (saves VRAM)"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("status", "lora_path", "steps_completed")
    FUNCTION = "train"
    OUTPUT_NODE = True
    CATEGORY = "flux2dev/training"

    def train(self, transformer, dataset_name, lora_name, max_train_steps, learning_rate,
              lora_rank=16, lora_alpha=16, resolution=1024,
              train_batch_size=1, gradient_accumulation_steps=1,
              seed=42, dataset_name_in=None,
              vae="auto", clip_l="auto", t5="auto", fp8_base=True):
        """Execute LoRA training on the prepared dataset."""

        # Use wired dataset_name_in if provided (from AutoCaption node)
        if dataset_name_in and dataset_name_in.strip():
            dataset_name = dataset_name_in

        print(f"[Flux2Dev] === TRAINER STARTED ===")
        print(f"[Flux2Dev] dataset_name='{dataset_name}', lora_name='{lora_name}'")
        print(f"[Flux2Dev] dataset_name_in='{dataset_name_in}', steps={max_train_steps}, lr={learning_rate}")

        if self.is_training:
            return ("Error: Training already in progress.", "", 0)

        # ── Validate prerequisites ────────────────────────────────────────
        if not TORCH_AVAILABLE:
            return ("Error: PyTorch not available.", "", 0)
        if not DIFFUSERS_AVAILABLE:
            return ("Error: diffusers not installed. Run: pip install diffusers>=0.30.0", "", 0)

        try:
            from peft import LoraConfig, get_peft_model
        except ImportError:
            return ("Error: peft not installed. Run: pip install peft>=0.7.0", "", 0)

        # ── Validate dataset ──────────────────────────────────────────────
        dataset_mgr = DatasetManager(dataset_name)
        sample_count = dataset_mgr.get_sample_count()
        if sample_count == 0:
            msg = "Error: Dataset is empty. Use 'Flux2 Dev Auto-Caption Dataset' node first."
            print(f"[Flux2Dev] {msg}")
            return (msg, "", 0)

        print(f"[Flux2Dev] Dataset '{dataset_name}' has {sample_count} samples")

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

            # fp8 dtype for the base transformer weights (halves VRAM vs bf16)
            fp8_dtype = torch.float8_e4m3fn if (fp8_base and device == "cuda"
                                                and hasattr(torch, "float8_e4m3fn")) else dtype

            print(f"[Flux2Dev] Starting LoRA training on device: {device}, dtype: {dtype}, transformer dtype: {fp8_dtype}")
            print(f"[Flux2Dev] Dataset: {dataset_name} ({sample_count} samples)")
            print(f"[Flux2Dev] LoRA config: rank={lora_rank}, alpha={lora_alpha}")
            print(f"[Flux2Dev] Training: steps={max_train_steps}, lr={learning_rate}, batch={train_batch_size}")

            # ── Resolve model paths from ComfyUI folder_paths ────────────
            transformer_path = None
            vae_path = None
            clip_l_path = None
            t5_path = None

            if COMFY_AVAILABLE:
                # Resolve transformer path
                try:
                    transformer_path = folder_paths.get_full_path("unet", transformer)
                except:
                    pass
                if not transformer_path:
                    try:
                        transformer_path = folder_paths.get_full_path("diffusion_models", transformer)
                    except:
                        pass
                # Resolve VAE
                if vae != "auto":
                    try:
                        vae_path = folder_paths.get_full_path("vae", vae)
                    except:
                        pass
                # Resolve CLIP-L
                if clip_l != "auto":
                    try:
                        clip_l_path = folder_paths.get_full_path("clip", clip_l)
                    except:
                        pass
                # Resolve T5
                if t5 != "auto":
                    try:
                        t5_path = folder_paths.get_full_path("clip", t5)
                    except:
                        pass
                    if not t5_path:
                        try:
                            t5_path = folder_paths.get_full_path("text_encoders", t5)
                        except:
                            pass

            if not transformer_path or not os.path.isfile(transformer_path):
                return (f"Error: Transformer model not found: {transformer}", "", 0)

            print(f"[Flux2Dev] Transformer: {transformer_path}")
            if vae_path:
                print(f"[Flux2Dev] VAE: {vae_path}")
            if clip_l_path:
                print(f"[Flux2Dev] CLIP-L: {clip_l_path}")
            if t5_path:
                print(f"[Flux2Dev] T5: {t5_path}")

            # ── Resolve HF token (needed for config downloads) ─────────────
            hf_token = None
            hf_token_path = os.path.join(str(BASE_DIR), "hf_token.json")
            if os.path.exists(hf_token_path):
                with open(hf_token_path, "r") as f:
                    token_data = json.load(f)
                    hf_token = token_data.get("token", token_data.get("hf_token", None))
                print(f"[Flux2Dev] Using HF token from hf_token.json")
            if not hf_token:
                hf_token = os.environ.get("HF_TOKEN", os.environ.get("HUGGING_FACE_HUB_TOKEN", None))
                if hf_token:
                    print(f"[Flux2Dev] Using HF token from environment")
            if not hf_token:
                try:
                    from huggingface_hub import HfFolder
                    hf_token = HfFolder.get_token()
                    if hf_token:
                        print(f"[Flux2Dev] Using cached HF login token")
                except:
                    pass

            if not hf_token:
                return (
                    "Error: HuggingFace token required (even for local models, config must be downloaded).\n"
                    "Create hf_token.json in the node folder with {\"token\": \"hf_YOUR_TOKEN\"}\n"
                    "Or run: huggingface-cli login\n"
                    "Get token at: https://huggingface.co/settings/tokens",
                    "", 0
                )

            # ── Load transformer from local file ──────────────────────────
            # Load in fp8 when fp8_base=True so the weights stay quantized
            # on CPU and move to GPU at ~12 GB instead of ~24 GB (bf16).
            print(f"[Flux2Dev] Loading transformer from: {transformer_path} (dtype={fp8_dtype})")

            # Detect key format by scanning ALL metadata keys (no tensor data loaded).
            # ComfyUI/original FLUX format uses keys like 'time_in.in_layer.bias'.
            # Diffusers format uses keys like 'time_text_embed.timestep_embedder.*'.
            from safetensors import safe_open as _safe_open
            from safetensors.torch import load_file as _load_sf
            with _safe_open(transformer_path, framework="pt", device="cpu") as _sf:
                _all_keys = list(_sf.keys())
            _is_comfyui_format = any(k == "time_in.in_layer.bias" or k == "time_in.in_layer.weight"
                                     for k in _all_keys)
            print(f"[Flux2Dev] Key format: {'ComfyUI' if _is_comfyui_format else 'diffusers'} "
                  f"({len(_all_keys)} keys total)")

            if _is_comfyui_format:
                transformer_model = FluxTransformer2DModel.from_single_file(
                    transformer_path,
                    torch_dtype=fp8_dtype,
                    token=hf_token,
                )
            else:
                # File already uses diffusers key names — load config from HF,
                # create an empty model, then load weights directly.
                print(f"[Flux2Dev] Loading diffusers-format weights directly...")
                from huggingface_hub import hf_hub_download
                import json as _json
                config_path = hf_hub_download(
                    "black-forest-labs/FLUX.1-dev",
                    filename="transformer/config.json",
                    token=hf_token,
                )
                with open(config_path) as _f:
                    _cfg = _json.load(_f)
                transformer_model = FluxTransformer2DModel(**_cfg)
                _sd = _load_sf(transformer_path, device="cpu")
                # Cast to fp8_dtype if needed (file may be mixed precision)
                if fp8_dtype != dtype:
                    _sd = {k: v.to(fp8_dtype) if v.is_floating_point() else v
                           for k, v in _sd.items()}
                missing, unexpected = transformer_model.load_state_dict(_sd, strict=False)
                if unexpected:
                    print(f"[Flux2Dev] Ignored {len(unexpected)} unexpected keys (fp8 scale tensors)")
            print(f"[Flux2Dev] Transformer loaded successfully")

            # ── Load VAE ──────────────────────────────────────────────────
            vae_model = None
            if vae_path:
                print(f"[Flux2Dev] Loading VAE from: {vae_path}")
                try:
                    from safetensors.torch import load_file as load_safetensors
                    from diffusers import AutoencoderKL
                    # Try Flux2-specific VAE first
                    try:
                        from diffusers import AutoencoderKLFlux2
                        vae_model = AutoencoderKLFlux2.from_single_file(vae_path, torch_dtype=dtype, token=hf_token)
                    except Exception:
                        # Flux2 VAE has 32 channels, from_single_file may not support it
                        # Fall back to letting the pipeline handle it
                        print(f"[Flux2Dev] Local VAE loading failed (FLUX.2 uses 32-channel VAE). Pipeline will download from HF.")
                        vae_model = None
                except Exception as e:
                    print(f"[Flux2Dev] VAE load error: {e}. Pipeline will download from HF.")
                    vae_model = None
                if vae_model:
                    print(f"[Flux2Dev] VAE loaded locally")

            # ── Load CLIP-L text encoder from local file ──────────────────
            clip_l_model = None
            if clip_l_path:
                print(f"[Flux2Dev] Loading CLIP-L from: {clip_l_path}")
                try:
                    from transformers import CLIPTextModel
                    clip_l_model = CLIPTextModel.from_single_file(clip_l_path, torch_dtype=dtype)
                    print(f"[Flux2Dev] CLIP-L loaded locally")
                except Exception as e:
                    print(f"[Flux2Dev] CLIP-L load error: {e}. Pipeline will download from HF.")
                    clip_l_model = None

            # ── Load T5 text encoder from local file ──────────────────────
            t5_model = None
            if t5_path:
                print(f"[Flux2Dev] Loading T5 from: {t5_path}")
                try:
                    from transformers import T5EncoderModel
                    t5_model = T5EncoderModel.from_single_file(t5_path, torch_dtype=dtype)
                    print(f"[Flux2Dev] T5 loaded locally")
                except Exception as e:
                    print(f"[Flux2Dev] T5 load error: {e}. Pipeline will download from HF.")
                    t5_model = None

            # ── Free all ComfyUI-cached models from VRAM before training ──
            # ComfyUI keeps the inference pipeline loaded in VRAM between runs.
            # We must evict everything to make room for the training transformer.
            if COMFY_AVAILABLE:
                print(f"[Flux2Dev] Unloading ComfyUI models from VRAM...")
                mm.unload_all_models()
                mm.soft_empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                free_gb = torch.cuda.mem_get_info()[0] / 1024**3
                total_gb = torch.cuda.mem_get_info()[1] / 1024**3
                print(f"[Flux2Dev] VRAM after cleanup: {free_gb:.1f} GB free / {total_gb:.1f} GB total")

            # ── Move transformer to GPU now (before pipeline construction) ──
            # We keep text encoders and VAE on CPU to save VRAM.
            print(f"[Flux2Dev] Moving transformer to {device}...")
            transformer_model = transformer_model.to(device)

            # ── Build pipeline ────────────────────────────────────────────
            pipeline_kwargs = {
                "transformer": transformer_model,
                "torch_dtype": dtype,
                "token": hf_token,
            }
            if vae_model is not None:
                pipeline_kwargs["vae"] = vae_model
            if clip_l_model is not None:
                pipeline_kwargs["text_encoder"] = clip_l_model
            if t5_model is not None:
                pipeline_kwargs["text_encoder_2"] = t5_model

            # Use FluxPipeline (FLUX.1-dev) — the fp8mixed file is FLUX.1-dev.
            # DEFAULT_FLUX_MODEL points to FLUX.2 which uses a different arch.
            flux1_dev_model = "black-forest-labs/FLUX.1-dev"
            print(f"[Flux2Dev] Building FluxPipeline from {flux1_dev_model}...")
            try:
                pipe = FluxPipeline.from_pretrained(
                    flux1_dev_model,
                    **pipeline_kwargs,
                )
            except Exception as e:
                error_msg = str(e)
                if "401" in error_msg or "gated" in error_msg.lower():
                    return (
                        f"Error: Need HF token for pipeline config.\n"
                        f"Create hf_token.json with {{\"token\": \"hf_YOUR_TOKEN\"}} in:\n"
                        f"{str(BASE_DIR)}\n"
                        f"Get token at: https://huggingface.co/settings/tokens",
                        "", 0
                    )
                return (f"Error loading pipeline: {error_msg}", "", 0)

            # Ensure text encoders and VAE are on CPU (in case pipeline moved them)
            if hasattr(pipe, 'text_encoder') and pipe.text_encoder is not None:
                pipe.text_encoder.to("cpu")
            if hasattr(pipe, 'text_encoder_2') and pipe.text_encoder_2 is not None:
                pipe.text_encoder_2.to("cpu")
            if hasattr(pipe, 'vae') and pipe.vae is not None:
                pipe.vae.to("cpu")
            # Use our already-GPU transformer, not pipe.transformer
            transformer_model = pipe.transformer

            # ── Configure LoRA ────────────────────────────────────────────
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=DEFAULT_LORA_CONFIG["target_modules"],
                lora_dropout=DEFAULT_LORA_CONFIG["dropout"],
            )

            transformer_model = get_peft_model(transformer_model, lora_config)

            # fp8 tensors cannot accumulate gradients — cast only the trainable
            # LoRA adapter parameters to bf16 so they can be updated normally.
            if fp8_dtype != dtype:
                for name, param in transformer_model.named_parameters():
                    if param.requires_grad:
                        param.data = param.data.to(dtype)

            trainable_params = sum(p.numel() for p in transformer_model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in transformer_model.parameters())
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

                    img_tensor = torch.from_numpy(np.array(image)).float() / 127.5 - 1.0
                    img_tensor = img_tensor.permute(2, 0, 1)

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
                transformer_model.parameters(),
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

            transformer_model.train()
            # VAE and text encoders stay on CPU; only the transformer is on GPU.
            vae = pipe.vae.to("cpu")
            vae.eval()
            # FrozenDict doesn't support attribute access — use dict lookup.
            # FLUX.2 uses scaling_factor=0.3611, shift_factor=0.1159.
            vae_config = vae.config if hasattr(vae.config, 'get') else vae.config
            vae_scaling_factor = (vae_config.get("scaling_factor", 0.3611)
                                  if hasattr(vae_config, 'get')
                                  else getattr(vae_config, 'scaling_factor', 0.3611))
            vae_shift_factor = (vae_config.get("shift_factor", 0.1159)
                                if hasattr(vae_config, 'get')
                                else getattr(vae_config, 'shift_factor', 0.1159))
            print(f"[Flux2Dev] VAE scaling_factor={vae_scaling_factor}, shift_factor={vae_shift_factor}")

            global_step = 0
            loss_history = []

            print(f"[Flux2Dev] Beginning training loop...")

            while global_step < max_train_steps:
                for batch in train_dataloader:
                    if global_step >= max_train_steps:
                        break

                    pixel_values = batch["pixel_values"].to("cpu", dtype=dtype)
                    captions = batch["caption"]

                    with torch.no_grad():
                        # Encode on CPU, then move latents to GPU.
                        # FLUX.2 VAE: latents = (sample - shift_factor) * scaling_factor
                        latents = vae.encode(pixel_values).latent_dist.sample()
                        latents = ((latents - vae_shift_factor) * vae_scaling_factor).to(device, dtype=dtype)

                    with torch.no_grad():
                        # Run text encoders on CPU, move embeddings to GPU
                        text_inputs = pipe.tokenizer(
                            captions,
                            padding="max_length",
                            max_length=pipe.tokenizer.model_max_length,
                            truncation=True,
                            return_tensors="pt",
                        ).to("cpu")
                        text_embeddings = pipe.text_encoder(**text_inputs)[0].to(device, dtype=dtype)

                        text_inputs_2 = pipe.tokenizer_2(
                            captions,
                            padding="max_length",
                            max_length=pipe.tokenizer_2.model_max_length if hasattr(pipe.tokenizer_2, 'model_max_length') else 256,
                            truncation=True,
                            return_tensors="pt",
                        ).to("cpu")
                        pooled_text_embeddings = pipe.text_encoder_2(**text_inputs_2)[0].to(device, dtype=dtype)

                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(
                        0, pipe.scheduler.config.num_train_timesteps,
                        (latents.shape[0],), device=device
                    ).long()

                    noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)

                    model_pred = transformer_model(
                        hidden_states=noisy_latents,
                        timestep=timesteps,
                        encoder_hidden_states=text_embeddings,
                        pooled_projections=pooled_text_embeddings,
                        return_dict=False,
                    )[0]

                    loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                    loss = loss / gradient_accumulation_steps
                    loss.backward()

                    if (global_step + 1) % gradient_accumulation_steps == 0:
                        torch.nn.utils.clip_grad_norm_(transformer_model.parameters(), 1.0)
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

            transformer_model.save_pretrained(str(lora_output_path))

            if SAFETENSORS_AVAILABLE:
                from safetensors.torch import save_file as save_safetensors
                lora_state_dict = {}
                for name, param in transformer_model.named_parameters():
                    if param.requires_grad:
                        lora_state_dict[name] = param.data.cpu()
                safetensors_path = lora_output_path / f"{lora_name}.safetensors"
                save_safetensors(lora_state_dict, str(safetensors_path))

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
                "avg_loss_last_100": float(np.mean(loss_history[-100:])) if loss_history else None,
                "duration_seconds": duration,
                "trained_at": datetime.now().isoformat(),
                "device": device,
                "dtype": str(dtype),
            }
            with open(lora_output_path / "training_metadata.json", "w") as f:
                json.dump(training_meta, f, indent=2)

            del transformer_model, vae, pipe, optimizer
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
            print(f"[Flux2Dev] {status}")
            return (status, str(lora_output_path), global_step)

        except Exception as e:
            import traceback
            error_msg = f"Training failed: {str(e)}\n{traceback.format_exc()}"
            print(f"[Flux2Dev] {error_msg}")
            return (error_msg, "", 0)

        finally:
            self.is_training = False
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()


# ─── Node 4: LoRA Loader ─────────────────────────────────────────────────────

class Flux2DevLoRALoaderNode:
    """
    Load a trained LoRA adapter and apply it to a Flux 2 Dev model.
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
    OUTPUT_NODE = True
    CATEGORY = "flux2dev/lora"

    def load_lora(self, lora_name, lora_strength=1.0, model_path=""):
        """Load a LoRA adapter and return the modified pipeline."""

        if not TORCH_AVAILABLE or not DIFFUSERS_AVAILABLE:
            return (None, "Error: PyTorch and diffusers are required.")

        try:
            from diffusers import Flux2Pipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

            flux_model_id = model_path if model_path.strip() else DEFAULT_FLUX_MODEL

            lora_path = self._resolve_lora_path(lora_name)
            if lora_path is None:
                return (None, f"Error: LoRA '{lora_name}' not found. "
                             f"Searched in: {LORA_OUTPUT_DIR}")

            if self.pipe is None:
                print(f"[Flux2Dev] Loading base pipeline: {flux_model_id}")
                self.pipe = Flux2Pipeline.from_pretrained(
                    flux_model_id,
                    torch_dtype=dtype,
                )
                self.pipe.to(device)

            print(f"[Flux2Dev] Loading LoRA: {lora_path} (strength={lora_strength})")

            if str(lora_path).endswith(".safetensors"):
                self.pipe.load_lora_weights(
                    str(lora_path.parent),
                    weight_name=lora_path.name,
                    adapter_name=lora_name,
                )
            else:
                self.pipe.load_lora_weights(
                    str(lora_path),
                    adapter_name=lora_name,
                )

            self.pipe.set_adapters([lora_name], adapter_weights=[lora_strength])
            self.current_lora = lora_name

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
        if os.path.exists(lora_name):
            return Path(lora_name)

        candidate = LORA_OUTPUT_DIR / lora_name
        if candidate.exists():
            return candidate

        safetensors_candidate = LORA_OUTPUT_DIR / lora_name / f"{lora_name}.safetensors"
        if safetensors_candidate.exists():
            return safetensors_candidate

        models_candidate = MODELS_DIR / lora_name
        if models_candidate.exists():
            return models_candidate

        return None


# ─── Node 5: Generate with LoRA ──────────────────────────────────────────────

class Flux2DevLoRAGenerateNode:
    """
    Generate images using Flux 2 Dev with an optionally loaded LoRA adapter.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Enter your prompt with trigger word, e.g., 'a photo of sks car'",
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
                    "step": 0.1,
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
    OUTPUT_NODE = True
    CATEGORY = "flux2dev/generate"

    def generate(self, prompt, width, height, num_inference_steps, guidance_scale,
                 pipeline=None, seed=-1, negative_prompt="", model_path=""):
        """Generate an image using Flux 2 Dev with optional LoRA."""

        if not TORCH_AVAILABLE or not DIFFUSERS_AVAILABLE:
            return (pil_to_tensor(Image.new("RGB", (width, height), (128, 0, 0))),
                    "Error: PyTorch and diffusers are required.")

        try:
            from diffusers import Flux2Pipeline

            if seed == -1:
                seed = torch.randint(0, 2**31, (1,)).item()

            generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

            if pipeline is not None:
                pipe = pipeline
            else:
                flux_model_id = model_path if model_path.strip() else DEFAULT_FLUX_MODEL
                print(f"[Flux2Dev] Loading pipeline for generation: {flux_model_id}")
                pipe = Flux2Pipeline.from_pretrained(flux_model_id, torch_dtype=dtype)
                pipe.to(device)

            print(f"[Flux2Dev] Generating: '{prompt[:60]}...' ({width}x{height}, steps={num_inference_steps})")

            result = pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )

            pil_image = result.images[0]
            image_tensor = pil_to_tensor(pil_image)

            info = (
                f"Generated with Flux 2 Dev\n"
                f"  Prompt: {prompt[:100]}\n"
                f"  Size: {width}x{height}\n"
                f"  Steps: {num_inference_steps}\n"
                f"  CFG: {guidance_scale}\n"
                f"  Seed: {seed}"
            )

            return (image_tensor, info)

        except Exception as e:
            import traceback
            error_msg = f"Generation failed: {str(e)}\n{traceback.format_exc()}"
            print(f"[Flux2Dev] {error_msg}")
            return (pil_to_tensor(Image.new("RGB", (width, height), (128, 0, 0))), error_msg)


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
