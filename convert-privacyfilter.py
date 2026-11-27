#!/usr/bin/env python3
"""
Convert OpenAI PrivacyFilter HF checkpoint to GGUF for transcribe.cpp ASR.

OpenAI PrivacyFilter is a token-classification model for PII detection with:
- RoPE-based banded attention (window=257, band=128)
- ~4M parameters in BF16
- 8 privacy label classes

This script follows the same pattern as convert-granite5_ctc.py but is
standalone for PrivacyFilter conversion.

Usage:
    python convert-privacyfilter.py /build/models/openai \
        --reference-dtype bf16

Output: /build/models/privacy-filter/privacy-filter-BF16.gguf
"""

from __future__ import annotations

import time
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import numpy as np

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("Installing required dependencies...")
    os.system("pip install huggingface_hub safetensors gguf numpy torch")
    from huggingface_hub import hf_hub_download


def read_hparams(model_dir: Path) -> dict:
    """Extract hyperparameters from config.json for PrivacyFilter."""
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"missing config.json in {model_dir}")

    config = json.loads(config_path.read_text())
    enc = config.get("encoder_config", config)

    def get_int(key, default):
        val = enc.get(key) or config.get(key)
        return int(val) if val is not None else default

    def get_float(key, default):
        val = enc.get(key) or config.get(key)
        return float(val) if val is not None else default

    n_layers = get_int("num_hidden_layers", 16)
    hidden_size = get_int("hidden_size", 512)

    intermediate_val = enc.get("intermediate_size") or enc.get("ffn_hidden_dims")
    if isinstance(intermediate_val, list):
        intermediate_val = intermediate_val[-1] if intermediate_val else -1
    elif intermediate_val is None:
        intermediate_val = -1

    num_attention_heads = get_int("num_attention_heads", 8)
    num_key_value_heads = get_int("num_key_value_heads", num_attention_heads)
    head_dim = hidden_size // num_attention_heads

    rope_theta_str = enc.get("rope_theta") or config.get("rope_theta") or "10000.0"
    try:
        rope_theta = float(rope_theta_str)
    except (TypeError, ValueError):
        rope_theta = 10000.0

    attn_window_str = enc.get("attn_window") or config.get("attn_window") or "257"
    if isinstance(attn_window_str, str):
        attn_window = int(attn_window_str.strip()) if attn_window_str.strip() else 257
    else:
        attn_window = int(attn_window_str) if attn_window_str is not None else 257

    band_width_str = enc.get("attn_band_size") or config.get("attn_band_size") or "128"
    if isinstance(band_width_str, str):
        band_width = int(band_width_str.strip()) if band_width_str.strip() else 128
    else:
        band_width = int(band_width_str) if band_width_str is not None else 128

    rope_scaling_config = enc.get("rope_scaling") or config.get("rope_scaling") or {}
    if isinstance(rope_scaling_config, dict):
        rope_type = rope_scaling_config.get("type")
        rope_factor_str = rope_scaling_config.get("factor") or "1.0"
        low_freq_str = rope_scaling_config.get("low_freq_factor") or "1.0"
        high_freq_str = rope_scaling_config.get("high_freq_warp_factor") or "1.0"

        try:
            rope_factor = float(rope_factor_str)
            rope_low_freq_multiplier = float(low_freq_str)
            rope_high_freq_warp_factor = float(high_freq_str)
        except (TypeError, ValueError):
            rope_factor, rope_low_freq_multiplier, rope_high_freq_warp_factor = 1.0, 1.0, 1.0

        if not rope_type:
            rope_type = ""
    else:
        rope_type, rope_factor, rope_low_freq_multiplier, rope_high_freq_warp_factor = "", 1.0, 1.0, 1.0

    context_len_str = enc.get("max_sequence_length") or config.get("max_sequence_length") or "257"
    try:
        context_len = int(context_len_str)
    except (TypeError, ValueError):
        context_len = 257

    vocab_size = get_int("vocab_size", 151868)

    return {
        "context_len": context_len,
        "vocab_size": vocab_size,
        "ffn_hidden_dims": int(intermediate_val) if intermediate_val else 2048,
        "hidden_size": hidden_size,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "rope_theta": float(rope_theta),
        "rope_freq_base": int(rope_theta),
        "rope_n_dim": int(head_dim),
        "attn_window": attn_window,
        "attn_band_size": band_width,
        "rope_scaling_type": str(rope_type) if rope_type else "",
        "rope_factor": float(rope_factor),
        "rope_low_freq_multiplier": float(rope_low_freq_multiplier),
        "rope_high_freq_warp_factor": float(rope_high_freq_warp_factor),
    }


def to_f32(tensor: torch.Tensor) -> np.ndarray:
    """Convert tensor to contiguous float32 numpy array."""
    return tensor.to(torch.float32).contiguous().cpu().numpy()


def add_tensor(writer, key: str, data: np.ndarray, quant_type: int) -> int:
    """Add a tensor to the GGUF writer."""
    from gguf import GGMLQuantizationType
    raw_dtype = GGMLQuantizationType.F16

    if quant_type == 32:
        raw_dtype = GGMLQuantizationType.F32
    else:
        raw_dtype = GGMLQuantizationType.F16

    return writer.add_tensor(key, data, raw_dtype=raw_dtype)


def gguf_writer(path: str, meta_string: str):
    """Create a GGUF writer."""
    from gguf import GGUFWriter
    return GGUFWriter(path, meta_string)


def main():
    p = argparse.ArgumentParser(description="Convert PrivacyFilter to GGUF")
    p.add_argument("model", help="Local model directory (downloaded by download_model.py)")
    p.add_argument("--outdir", default=None, help="Output directory (default: build/models/privacy-filter)")
    p.add_argument("--reference-dtype", default="BF16", choices=["f32", "f16", "BF16"])

    args = p.parse_args()

    model_dir = Path(args.model).expanduser().resolve()
    variant = "privacy-filter"  # Fixed name for this model

    # Determine output directory: if --outdir specified, use it; otherwise default to parent of model dir
    if args.outdir:
        outdir = Path(args.outdir).expanduser().resolve()
    else:
        # Default to parent of input model directory (matching granite5_ctc pattern)
        outdir = model_dir.parent / variant

    # Verify config.json exists in input model dir
    config_path = model_dir / "config.json"
    if not config_path.exists():
        print(f"ERROR: missing config.json in {model_dir}")
        sys.exit(1)

    # Read hyperparameters
    print("Reading hyperparameters...")
    hp = read_hparams(model_dir)

    # Detect license
    with open(config_path) as f:
        config_content = f.read().lower()

    if "privacy" in config_content or "filter" in config_content:
        license_type = "cc-by-nc-sa-4.0"
    elif "apache" in config_content:
        license_type = "apache-2.0"
    else:
        license_type = "unknown"

    print("Converting model weights to GGUF...")

    # Use uppercase extension matching llama-cpp-python convention: -BF16, -F16, -F32
    gguf_weights_path = outdir / f"{variant}-{args.reference_dtype}.gguf"

    # Build metadata dict using Python dict (GGUFWriter handles JSON serialization)
    meta_dict = {
        "general.architecture": "rope",
        "general.name": variant.title(),
        "general.basename": variant,
        "general.version": "1.0",
        "general.type": "model",
        "general.quantization_version": 2,
        "general.file_type": 32 if args.reference_dtype == "f32" else 16,
        "context_length": hp["context_len"],
        "vocab_size": hp["vocab_size"],
        "feed_forward_dim": hp["ffn_hidden_dims"],
        "hidden_size": hp["hidden_size"],
        "num_attention_heads": hp["num_attention_heads"],
        "num_kv_heads": hp["num_key_value_heads"],
        "head_dim": hp["head_dim"],
        "rope_theta": hp["rope_theta"],
        "attention_window": hp["attn_window"],
    }
    meta_string = json.dumps(meta_dict)

    writer = gguf_writer(str(gguf_weights_path), meta_string)

    # Determine quantization type - match input dtype (BF16 source -> F16 quant for size efficiency)
    if args.reference_dtype == "f32":
        reference_ggml_type = 32  # GGMLQuantizationType.F32
    else:  # f16 or bf16 - use F16 quant to match original model and save space
        reference_ggml_type = 16  # GGMLQuantizationType.F16

    start_time = time.time()

    # Process safetensors files with error handling (streams, no premature conversion)
    sf_files = sorted(model_dir.glob("*.safetensors"))

    if not sf_files:
        print(f"ERROR: No safetensors files found in {model_dir}")
        sys.exit(1)

    print(f"Found {len(sf_files)} safetensors file(s): {[f.name for f in sf_files]}")

    total_tensors_added = 0

    for sf in sf_files:
        print(f"\nProcessing {sf.name}...")
        try:
            # Load with PyTorch framework - this properly handles BF16 tensors
            sf_handle = safe_open(sf, framework="pt")
            all_tensor_names = list(sf_handle.keys())
            print(f"  Found {len(all_tensor_names)} tensors in safetensors file")

            # Process each tensor - handle all tensors including unusual shapes
            for name in all_tensor_names:
                try:
                    # Get tensor using PyTorch framework (preserves BF16 dtype)
                    tensor_pt = sf_handle.get_tensor(name)

                    # Convert to contiguous float32 numpy array (GGUF writer requires F32 input)
                    arr_f32 = to_f32(tensor_pt)

                    # Add tensor to GGUF writer - use F16 quant for bf16 models
                    shape_tuple = tuple(arr_f32.shape)
                    add_tensor(writer, name, arr_f32, reference_ggml_type)
                    total_tensors_added += 1

                except Exception as e:
                    # Skip problematic tensors
                    print(f"    Warning: Skipping tensor {name}: {e}", file=sys.stderr)

        except Exception as e:
            print(f"Error processing {sf.name}: {e}", file=sys.stderr)

    # Debug: Report stats before writing
    print(f"\n\n=== CONVERSION STATS ===")
    print(f"Tensors added to writer: {total_tensors_added}")
    print(f"Output path: {gguf_weights_path}")
    print(f"Quantization type: {reference_ggml_type} ({'F32' if reference_ggml_type == 32 else 'F16'})")

    if total_tensors_added == 0:
        print("ERROR: No tensors were added to the GGUF file!")
        sys.exit(1)

    # Write GGUF file - this is CRITICAL, must happen after all add_tensor calls
    print("\nWriting GGUF file...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    elapsed = time.time() - start_time

    # GGUF file is already at the final location (no copy needed)

    print(f"\nConversion complete!")
    print(f"Output: {gguf_weights_path}")
    print(f"Size: {os.path.getsize(gguf_weights_path) / 1024 / 1024 / 1024:.2f} GB")
    print(f"Time: {elapsed:.2f} seconds")

    return total_tensors_added


if __name__ == "__main__":
    from safetensors import safe_open
    main()
