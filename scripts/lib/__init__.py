"""
Quantization policy for PrivacyFilter architecture.

This module provides the preset matrices used by quantize-all.py to determine
which quantization presets to generate for a given model architecture.
"""

from __future__ import annotations

# Default preset matrix - will be overridden per-architecture
DERIVED_PRESETS = tuple()  # type: ignore[assignment]


def derived_presets_for_arch(arch: str | None) -> str | None:
    """Return presets derived from architecture, or default matrix."""
    if arch is None:
        return DERIVED_PRESETS
    
    # PrivacyFilter (RoPE-based token classification) uses Q8_0 and Q4_K_M tiers
    privacy_presets = ("Q8_0", "Q4_K_M")
    
    # Map architecture to its preset matrix
    if arch.lower() in ("rope", "privacyfilter"):
        return privacy_presets
    
    # Fall back to default (empty) - will use only what's explicitly requested
    return DERIVED_PRESETS


def validate_preset(preset: str) -> str:
    """Validate a preset name against known quantization presets."""
    valid_presets = ("Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", 
                     "Q3_K_M", "Q3_K_S", "Q2_K", "IQ2_XS", "IQ3_XXS", "IQ1_S")
    if preset not in valid_presets:
        raise ValueError(f"Invalid preset: {preset}. Valid presets are: {', '.join(valid_presets)}")
    return preset
