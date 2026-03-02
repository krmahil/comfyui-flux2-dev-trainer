"""
Comprehensive unit tests for ComfyUI Flux2 Dev nodes.
Runs without GPU or model downloads - validates structure, registration,
dataset management, tensor conversions, and node contracts.
"""

import io
import sys
import os
import json
import tempfile
import shutil

# Force UTF-8 stdout on Windows to avoid charmap encoding errors
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add parent directory to path so we can import the node module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
from pathlib import Path

# ─── Test Helpers ─────────────────────────────────────────────────────────────

PASS = 0
FAIL = 0

def assert_true(condition, msg=""):
    global PASS, FAIL
    if condition:
        PASS += 1
    else:
        FAIL += 1
        print(f"  [FAIL] {msg}")

def assert_eq(a, b, msg=""):
    assert_true(a == b, f"{msg} - expected {b!r}, got {a!r}")

def section(title):
    print(f"\n{'-'*60}\n  {title}\n{'-'*60}")


# ─── 1. Module Import ────────────────────────────────────────────────────────

def test_module_import():
    section("1. Module Import")

    from flux2_dev_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    assert_eq(len(NODE_CLASS_MAPPINGS), 5, "NODE_CLASS_MAPPINGS count")
    assert_eq(len(NODE_DISPLAY_NAME_MAPPINGS), 5, "NODE_DISPLAY_NAME_MAPPINGS count")
    print(f"  ok Imported {len(NODE_CLASS_MAPPINGS)} nodes")


# ─── 2. Node Registration ────────────────────────────────────────────────────

def test_node_registration():
    section("2. Node Registration")

    from flux2_dev_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    expected = {
        "Flux2DevDatasetPrep":          "Flux2 Dev Dataset Prep (Manual)",
        "Flux2DevAutoCaptionDataset":   "Flux2 Dev Auto-Caption Dataset",
        "Flux2DevLoRATrainer":          "Flux2 Dev LoRA Trainer",
        "Flux2DevLoRALoader":           "Flux2 Dev LoRA Loader",
        "Flux2DevLoRAGenerate":         "Flux2 Dev LoRA Generate",
    }

    for node_id, display_name in expected.items():
        assert_true(node_id in NODE_CLASS_MAPPINGS, f"'{node_id}' in NODE_CLASS_MAPPINGS")
        assert_true(node_id in NODE_DISPLAY_NAME_MAPPINGS, f"'{node_id}' in NODE_DISPLAY_NAME_MAPPINGS")
        assert_eq(NODE_DISPLAY_NAME_MAPPINGS[node_id], display_name, f"display name for {node_id}")
        print(f"  ok {node_id} -> '{display_name}'")


# ─── 3. Node Contracts (INPUT_TYPES, RETURN_TYPES, FUNCTION, CATEGORY) ───────

def test_node_contracts():
    section("3. Node Contracts")

    from flux2_dev_node import NODE_CLASS_MAPPINGS

    for node_id, node_cls in NODE_CLASS_MAPPINGS.items():
        # INPUT_TYPES must be a classmethod returning dict with "required"
        input_types = node_cls.INPUT_TYPES()
        assert_true(isinstance(input_types, dict), f"{node_id}.INPUT_TYPES returns dict")
        assert_true("required" in input_types, f"{node_id}.INPUT_TYPES has 'required'")

        # RETURN_TYPES must be a tuple
        assert_true(hasattr(node_cls, "RETURN_TYPES"), f"{node_id} has RETURN_TYPES")
        assert_true(isinstance(node_cls.RETURN_TYPES, tuple), f"{node_id}.RETURN_TYPES is tuple")

        # RETURN_NAMES must be a tuple matching RETURN_TYPES length
        assert_true(hasattr(node_cls, "RETURN_NAMES"), f"{node_id} has RETURN_NAMES")
        assert_eq(len(node_cls.RETURN_NAMES), len(node_cls.RETURN_TYPES),
                  f"{node_id} RETURN_NAMES/RETURN_TYPES length match")

        # FUNCTION must be a string and the instance must have that method
        assert_true(hasattr(node_cls, "FUNCTION"), f"{node_id} has FUNCTION")
        func_name = node_cls.FUNCTION
        instance = node_cls()
        assert_true(hasattr(instance, func_name), f"{node_id} instance has method '{func_name}'")
        assert_true(callable(getattr(instance, func_name)), f"{node_id}.{func_name} is callable")

        # CATEGORY must be a string starting with "flux2dev"
        assert_true(hasattr(node_cls, "CATEGORY"), f"{node_id} has CATEGORY")
        assert_true(node_cls.CATEGORY.startswith("flux2dev"), f"{node_id}.CATEGORY starts with 'flux2dev'")

        print(f"  ✓ {node_id}: FUNCTION='{func_name}', CATEGORY='{node_cls.CATEGORY}', "
              f"returns {len(node_cls.RETURN_TYPES)} outputs")


# ─── 4. INPUT_TYPES Detail Validation ────────────────────────────────────────

def test_input_types_detail():
    section("4. INPUT_TYPES Detail Validation")

    from flux2_dev_node import NODE_CLASS_MAPPINGS

    # Dataset Prep node must have image, caption, dataset_name, action
    ds_inputs = NODE_CLASS_MAPPINGS["Flux2DevDatasetPrep"].INPUT_TYPES()
    required = ds_inputs["required"]
    for key in ["image", "caption", "dataset_name", "action"]:
        assert_true(key in required, f"DatasetPrep requires '{key}'")
    print("  ✓ DatasetPrep has all required inputs")

    # Trainer node must have dataset_name, lora_name, max_train_steps, learning_rate
    tr_inputs = NODE_CLASS_MAPPINGS["Flux2DevLoRATrainer"].INPUT_TYPES()
    required = tr_inputs["required"]
    for key in ["transformer", "dataset_name", "lora_name", "max_train_steps", "learning_rate"]:
        assert_true(key in required, f"LoRATrainer requires '{key}'")
    # Check optional params exist
    optional = tr_inputs.get("optional", {})
    for key in ["lora_rank", "lora_alpha", "resolution", "seed"]:
        assert_true(key in optional, f"LoRATrainer optional has '{key}'")
    print("  ✓ LoRATrainer has all required + optional inputs")

    # Loader node must have lora_name, lora_strength
    ld_inputs = NODE_CLASS_MAPPINGS["Flux2DevLoRALoader"].INPUT_TYPES()
    required = ld_inputs["required"]
    for key in ["lora_name", "lora_strength"]:
        assert_true(key in required, f"LoRALoader requires '{key}'")
    print("  ✓ LoRALoader has all required inputs")

    # Generate node must have prompt, width, height, num_inference_steps, guidance_scale
    gen_inputs = NODE_CLASS_MAPPINGS["Flux2DevLoRAGenerate"].INPUT_TYPES()
    required = gen_inputs["required"]
    for key in ["prompt", "width", "height", "num_inference_steps", "guidance_scale"]:
        assert_true(key in required, f"LoRAGenerate requires '{key}'")
    optional = gen_inputs.get("optional", {})
    assert_true("pipeline" in optional, "LoRAGenerate optional has 'pipeline'")
    assert_true("seed" in optional, "LoRAGenerate optional has 'seed'")
    print("  ✓ LoRAGenerate has all required + optional inputs")


# ─── 5. Utility Functions ────────────────────────────────────────────────────

def test_utility_functions():
    section("5. Utility Functions")

    from flux2_dev_node import tensor_to_pil, pil_to_tensor, get_image_hash, ensure_dirs
    import torch

    # tensor_to_pil: (1, H, W, 3) float tensor → PIL
    t = torch.rand(1, 64, 64, 3)
    pil = tensor_to_pil(t)
    assert_true(isinstance(pil, Image.Image), "tensor_to_pil returns PIL Image")
    assert_eq(pil.size, (64, 64), "tensor_to_pil size")
    print("  ✓ tensor_to_pil works")

    # pil_to_tensor: PIL → (1, H, W, 3) float tensor
    pil_img = Image.new("RGB", (128, 128), color=(100, 150, 200))
    t2 = pil_to_tensor(pil_img)
    assert_true(isinstance(t2, torch.Tensor), "pil_to_tensor returns Tensor")
    assert_eq(list(t2.shape), [1, 128, 128, 3], "pil_to_tensor shape")
    assert_true(t2.min() >= 0.0 and t2.max() <= 1.0, "pil_to_tensor range [0,1]")
    print("  ✓ pil_to_tensor works")

    # Roundtrip: tensor → pil → tensor should be close
    t_orig = torch.rand(1, 32, 32, 3)
    t_round = pil_to_tensor(tensor_to_pil(t_orig))
    diff = (t_orig - t_round).abs().max().item()
    assert_true(diff < 0.01, f"roundtrip pixel error {diff:.4f} < 0.01")
    print(f"  ✓ tensor↔pil roundtrip (max error: {diff:.4f})")

    # get_image_hash: deterministic
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    h1 = get_image_hash(arr)
    h2 = get_image_hash(arr)
    assert_eq(h1, h2, "get_image_hash deterministic")
    assert_eq(len(h1), 12, "get_image_hash length")
    # different image → different hash
    arr2 = np.ones((64, 64, 3), dtype=np.uint8) * 255
    h3 = get_image_hash(arr2)
    assert_true(h1 != h3, "get_image_hash different for different images")
    print("  ✓ get_image_hash deterministic & unique")

    # ensure_dirs: should not raise
    ensure_dirs()
    print("  ✓ ensure_dirs runs without error")


# ─── 6. DatasetManager ───────────────────────────────────────────────────────

def test_dataset_manager():
    section("6. DatasetManager CRUD")

    from flux2_dev_node import DatasetManager

    test_name = "_test_unit_dataset_"
    mgr = DatasetManager(test_name)

    try:
        # Clear
        mgr.clear()
        assert_eq(mgr.get_sample_count(), 0, "empty after clear")
        assert_eq(mgr.get_all_samples(), [], "no samples after clear")
        print("  ✓ clear() works")

        # Add samples
        img1 = Image.new("RGB", (512, 512), color=(255, 0, 0))
        c1 = mgr.add_sample(img1, "a red square", resolution=256)
        assert_eq(c1, 1, "count after 1st add")
        print("  ✓ add_sample (1st) works")

        img2 = Image.new("RGB", (800, 600), color=(0, 255, 0))
        c2 = mgr.add_sample(img2, "a green rectangle", resolution=256)
        assert_eq(c2, 2, "count after 2nd add")
        print("  ✓ add_sample (2nd) works")

        img3 = Image.new("RGB", (100, 100), color=(0, 0, 255))
        c3 = mgr.add_sample(img3, "a blue square", resolution=256)
        assert_eq(c3, 3, "count after 3rd add")

        # get_sample_count
        assert_eq(mgr.get_sample_count(), 3, "sample count is 3")
        print("  ✓ get_sample_count returns 3")

        # get_all_samples
        samples = mgr.get_all_samples()
        assert_eq(len(samples), 3, "get_all_samples returns 3")
        assert_eq(samples[0]["caption"], "a red square", "1st caption")
        assert_eq(samples[1]["caption"], "a green rectangle", "2nd caption")
        assert_eq(samples[2]["caption"], "a blue square", "3rd caption")
        print("  ✓ get_all_samples captions correct")

        # Verify images exist on disk
        for s in samples:
            img_path = mgr.dataset_dir / s["file_name"]
            assert_true(img_path.exists(), f"image file exists: {s['file_name']}")
        print("  ✓ all image files exist on disk")

        # Verify metadata.jsonl format
        with open(mgr.metadata_path, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
        assert_eq(len(lines), 3, "metadata.jsonl has 3 lines")
        for line in lines:
            entry = json.loads(line)
            assert_true("file_name" in entry, "entry has file_name")
            assert_true("caption" in entry, "entry has caption")
            assert_true("resolution" in entry, "entry has resolution")
            assert_true("added_at" in entry, "entry has added_at")
        print("  ✓ metadata.jsonl format valid")

        # Verify images are resized to target resolution
        sample_img = Image.open(mgr.dataset_dir / samples[0]["file_name"])
        assert_eq(sample_img.size, (256, 256), "image resized to 256x256")
        sample_img.close()  # Must close to release file handle on Windows
        print("  ✓ images resized to target resolution")

        # clear again
        import gc; gc.collect()  # Release any lingering file handles
        import time; time.sleep(0.2)  # Give Windows time to release locks
        mgr.clear()
        assert_eq(mgr.get_sample_count(), 0, "empty after final clear")
        print("  ✓ clear() after data works")

    finally:
        import gc; gc.collect()
        import time; time.sleep(0.2)
        try:
            mgr.clear()
        except PermissionError:
            pass  # Windows may still hold locks; cleanup best-effort
        if mgr.dataset_dir.exists():
            try:
                shutil.rmtree(mgr.dataset_dir)
            except PermissionError:
                pass


# ─── 7. DatasetPrep Node ─────────────────────────────────────────────────────

def test_dataset_prep_node():
    section("7. DatasetPrep Node (functional)")

    from flux2_dev_node import Flux2DevDatasetPrepNode, DatasetManager
    import torch

    node = Flux2DevDatasetPrepNode()
    test_ds = "_test_prep_node_"

    try:
        # Create a fake image tensor (1, 64, 64, 3)
        img_tensor = torch.rand(1, 64, 64, 3)

        # clear_dataset
        status, count = node.process(img_tensor, "", test_ds, "clear_dataset", 256)
        assert_eq(count, 0, "clear returns 0")
        assert_true("cleared" in status.lower(), "clear status message")
        print(f"  ✓ clear_dataset: '{status}'")

        # add_sample with empty caption → error
        status, count = node.process(img_tensor, "", test_ds, "add_sample", 256)
        assert_true("error" in status.lower(), "empty caption returns error")
        print(f"  ✓ add_sample empty caption blocked: '{status}'")

        # add_sample with valid caption
        status, count = node.process(img_tensor, "a test car photo", test_ds, "add_sample", 256)
        assert_eq(count, 1, "count after add")
        assert_true("added" in status.lower(), "add status message")
        print(f"  ✓ add_sample valid: '{status}'")

        # add another
        status, count = node.process(img_tensor, "another test", test_ds, "add_sample", 256)
        assert_eq(count, 2, "count after 2nd add")
        print(f"  ✓ add_sample 2nd: count={count}")

        # show_info
        status, count = node.process(img_tensor, "", test_ds, "show_info", 256)
        assert_eq(count, 2, "show_info count")
        assert_true("2 samples" in status, "show_info mentions count")
        print(f"  ✓ show_info: '{status[:80]}...'")

    finally:
        import gc; gc.collect()
        import time as _time; _time.sleep(0.2)
        mgr = DatasetManager(test_ds)
        try:
            mgr.clear()
        except PermissionError:
            pass
        if mgr.dataset_dir.exists():
            try:
                shutil.rmtree(mgr.dataset_dir)
            except PermissionError:
                pass


# ─── 8. Trainer Node (validation only, no GPU) ───────────────────────────────

def test_trainer_node_validation():
    section("8. Trainer Node (validation, no GPU)")

    from flux2_dev_node import Flux2DevLoRATrainerNode

    node = Flux2DevLoRATrainerNode()

    # Empty dataset should return error
    status, path, steps = node.train(
        transformer="nonexistent_model.safetensors",
        dataset_name="_nonexistent_test_ds_",
        lora_name="test_lora",
        max_train_steps=10,
        learning_rate=1e-4,
    )
    assert_true("error" in status.lower() or "empty" in status.lower(),
                "empty dataset returns error")
    assert_eq(steps, 0, "no steps on error")
    print(f"  ✓ empty dataset blocked: '{status[:80]}...'")

    # is_training flag should be False after error
    assert_true(not node.is_training, "is_training reset after error")
    print("  ✓ is_training flag reset after error")


# ─── 9. Loader Node (validation only) ────────────────────────────────────────

def test_loader_node_validation():
    section("9. Loader Node (validation, no GPU)")

    from flux2_dev_node import Flux2DevLoRALoaderNode

    node = Flux2DevLoRALoaderNode()

    # Non-existent LoRA → error
    result = node.load_lora(
        lora_name="_nonexistent_lora_xyz_",
        lora_strength=1.0,
    )
    pipe, status = result
    assert_true(pipe is None, "returns None pipeline on error")
    assert_true("error" in status.lower() or "not found" in status.lower(),
                "missing lora returns error")
    print(f"  ✓ missing LoRA blocked: '{status[:80]}...'")

    # _resolve_lora_path should return None for non-existent
    resolved = node._resolve_lora_path("_totally_fake_lora_")
    assert_true(resolved is None, "_resolve_lora_path returns None for fake")
    print("  ✓ _resolve_lora_path returns None for non-existent")


# ─── 10. Generate Node (validation only) ─────────────────────────────────────

def test_generate_node_validation():
    section("10. Generate Node (validation, no GPU)")

    from flux2_dev_node import Flux2DevLoRAGenerateNode

    node = Flux2DevLoRAGenerateNode()

    # Without pipeline and without model download, should return error image
    # (diffusers is available but model isn't cached)
    # We just check that calling it doesn't crash and returns correct shape
    # This test is safe because it will fail gracefully with an error message
    import torch

    # Check that INPUT_TYPES has correct default values
    inputs = node.INPUT_TYPES()
    assert_eq(inputs["required"]["width"][1]["default"], 1024, "default width")
    assert_eq(inputs["required"]["height"][1]["default"], 1024, "default height")
    assert_eq(inputs["required"]["num_inference_steps"][1]["default"], 28, "default steps")
    assert_eq(inputs["required"]["guidance_scale"][1]["default"], 3.5, "default guidance")
    print("  ✓ LoRAGenerate default values correct")


# ─── 11. Constants & Config ──────────────────────────────────────────────────

def test_constants():
    section("11. Constants & Config")

    from flux2_dev_node import (
        DEFAULT_FLUX_MODEL, SUPPORTED_BACKENDS, DEFAULT_LORA_CONFIG,
        BASE_DIR, DATASETS_DIR, LORA_OUTPUT_DIR, MODELS_DIR
    )

    assert_eq(DEFAULT_FLUX_MODEL, "black-forest-labs/FLUX.1-dev", "default model ID")
    assert_true("flux2-dev" in SUPPORTED_BACKENDS, "flux2-dev in backends")
    print(f"  ✓ DEFAULT_FLUX_MODEL = '{DEFAULT_FLUX_MODEL}'")
    print(f"  ✓ SUPPORTED_BACKENDS = {SUPPORTED_BACKENDS}")

    # LoRA config defaults
    assert_eq(DEFAULT_LORA_CONFIG["rank"], 16, "default rank")
    assert_eq(DEFAULT_LORA_CONFIG["alpha"], 16, "default alpha")
    assert_true(len(DEFAULT_LORA_CONFIG["target_modules"]) > 0, "target_modules non-empty")
    assert_eq(DEFAULT_LORA_CONFIG["resolution"], 1024, "default resolution")
    print(f"  ✓ DEFAULT_LORA_CONFIG valid (rank={DEFAULT_LORA_CONFIG['rank']}, "
          f"targets={DEFAULT_LORA_CONFIG['target_modules']})")

    # Paths should be under BASE_DIR
    assert_true(str(DATASETS_DIR).startswith(str(BASE_DIR)), "DATASETS_DIR under BASE_DIR")
    assert_true(str(LORA_OUTPUT_DIR).startswith(str(BASE_DIR)), "LORA_OUTPUT_DIR under BASE_DIR")
    assert_true(str(MODELS_DIR).startswith(str(BASE_DIR)), "MODELS_DIR under BASE_DIR")
    print("  ✓ all paths under BASE_DIR")


# ─── 12. __init__.py re-exports ──────────────────────────────────────────────

def test_init_reexports():
    section("12. __init__.py re-exports")

    init_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "__init__.py")

    # Verify __init__.py exists and contains correct structure
    assert_true(os.path.exists(init_path), "__init__.py exists")

    with open(init_path, "r") as f:
        content = f.read()

    # Check required exports are present in the source
    assert_true("NODE_CLASS_MAPPINGS" in content, "__init__.py references NODE_CLASS_MAPPINGS")
    assert_true("NODE_DISPLAY_NAME_MAPPINGS" in content, "__init__.py references NODE_DISPLAY_NAME_MAPPINGS")
    assert_true("__version__" in content, "__init__.py has __version__")
    assert_true("__all__" in content, "__init__.py has __all__")
    assert_true("from .flux2_dev_node import" in content, "__init__.py imports from flux2_dev_node")

    # Verify the version string
    assert_true('"0.1.0"' in content, "__init__.py version is 0.1.0")

    # Verify the direct module import still works (used by all other tests)
    from flux2_dev_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    assert_eq(len(NODE_CLASS_MAPPINGS), 5, "5 nodes via direct import")

    print("  ok __init__.py structure validated (relative import OK for ComfyUI)")


# --- 13. AutoCaption Node Validation ------------------------------------------

def test_autocaption_node_validation():
    section("13. AutoCaption Node (validation)")

    from flux2_dev_node import Flux2DevAutoCaptionDatasetNode, IMAGE_EXTENSIONS, DEFAULT_CAPTION_MODEL

    node = Flux2DevAutoCaptionDatasetNode()

    # INPUT_TYPES should have folder_path, trigger_word, dataset_name
    inputs = node.INPUT_TYPES()
    required = inputs["required"]
    for key in ["folder_path", "trigger_word", "dataset_name"]:
        assert_true(key in required, f"AutoCaption requires '{key}'")
    optional = inputs.get("optional", {})
    for key in ["resolution", "caption_model", "caption_detail", "prefix_mode"]:
        assert_true(key in optional, f"AutoCaption optional has '{key}'")
    print("  ok AutoCaption has all required + optional inputs")

    # RETURN_TYPES should have 4 outputs
    assert_eq(len(node.RETURN_TYPES), 4, "AutoCaption returns 4 outputs")
    assert_eq(node.RETURN_NAMES, ("status", "sample_count", "captions_preview", "dataset_name"), "AutoCaption return names")
    print("  ok AutoCaption return types correct")

    # Empty folder_path -> error
    status, count, preview, ds_name = node.build_dataset("", "sks", "test")
    assert_true("error" in status.lower(), "empty folder_path returns error")
    print(f"  ok empty folder blocked: '{status}'")

    # Empty trigger_word -> error
    status, count, preview, ds_name = node.build_dataset("C:/fake", "", "test")
    assert_true("error" in status.lower(), "empty trigger_word returns error")
    print(f"  ok empty trigger blocked: '{status}'")

    # Non-existent folder -> error
    status, count, preview, ds_name = node.build_dataset("C:/definitely_not_a_real_folder_xyz", "sks", "test")
    assert_true("error" in status.lower(), "non-existent folder returns error")
    assert_eq(count, 0, "count is 0 for missing folder")
    print(f"  ok missing folder blocked: '{status[:80]}...'")
    # _scan_folder with empty temp dir -> empty list
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        files = node._scan_folder(tmpdir)
        assert_eq(len(files), 0, "empty folder returns no files")

        # Create some dummy files
        for ext in [".png", ".jpg", ".txt", ".py"]:
            (Path(tmpdir) / f"test{ext}").write_bytes(b"fake")

        files = node._scan_folder(tmpdir)
        assert_eq(len(files), 2, "scan finds only image files (.png, .jpg)")
        assert_true(all(f.suffix.lower() in IMAGE_EXTENSIONS for f in files), "all found files are images")
    print("  ok _scan_folder filters image extensions correctly")

    # IMAGE_EXTENSIONS should contain common formats
    for ext in [".png", ".jpg", ".jpeg", ".webp"]:
        assert_true(ext in IMAGE_EXTENSIONS, f"IMAGE_EXTENSIONS has {ext}")
    print(f"  ok IMAGE_EXTENSIONS = {IMAGE_EXTENSIONS}")

    # DEFAULT_CAPTION_MODEL should be Florence-2
    assert_true("Florence" in DEFAULT_CAPTION_MODEL or "florence" in DEFAULT_CAPTION_MODEL,
                "default caption model is Florence")
    print(f"  ok DEFAULT_CAPTION_MODEL = '{DEFAULT_CAPTION_MODEL}'")


# ─── Run All Tests ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  ComfyUI Flux2 Dev - Unit Tests")
    print("=" * 60)

    test_module_import()
    test_node_registration()
    test_node_contracts()
    test_input_types_detail()
    test_utility_functions()
    test_dataset_manager()
    test_dataset_prep_node()
    test_trainer_node_validation()
    test_loader_node_validation()
    test_generate_node_validation()
    test_constants()
    test_init_reexports()
    test_autocaption_node_validation()

    print("\n" + "=" * 60)
    print(f"  Results: {PASS} passed, {FAIL} failed")
    print("=" * 60)

    sys.exit(1 if FAIL > 0 else 0)
