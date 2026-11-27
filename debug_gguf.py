#!/usr/bin/env python3
"""Debug script to check GGUF file after conversion."""
import sys
from pathlib import Path

try:
    from gguf.gguf_reader import GGUFReader
except ImportError:
    print("Installing gguf...")
    sys.exit(1)

if len(sys.argv) < 2:
    print("Usage: python debug_gguf.py <path>")
    sys.exit(1)

gguf_path = Path(sys.argv[1])
print(f"Checking GGUF file: {gguf_path}")
print(f"File exists: {gguf_path.exists()}")
print(f"File size: {gguf_path.stat().st_size} bytes")

try:
    reader = GGUFReader(str(gguf_path))
    print(f"\nGGUF Reader succeeded!")
    for key, value in sorted(reader.fields.items()):
        print(f"  {key}: {value}")
except Exception as e:
    print(f"\nGGUF Reader failed with error:")
    import traceback
    traceback.print_exc()
