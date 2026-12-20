"""Check that VLA-Adapter reference dumps follow the dump format, and compare two of them.

    python compare-dumps.py <dump folder>                  check the format only
    python compare-dumps.py <dump folder A> <dump folder B>  check both, then compare

A dump folder holds one PyTorch run of the original on fixed-input.json as three files,
vision / llm / policy.safetensors; models/vla-adapter-notes/B1-dump.md describes the format.
The check reports missing or extra files, keys missing from their file or not in the format,
tensors that are not F32, shapes that differ from the format, and NaN or Inf. The comparison
pairs the tensors by key: cosine >= 0.9999 passes, and the token ids must be equal.

Needs numpy and safetensors only.
"""

import math
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

MIN_COSINE = 0.9999

# File -> key -> shape, for fixed-input.json: 56 prompt tokens, so 633 rows in the LLM.
FILES = {
    "vision.safetensors": {
        "input.pixel_values": (1, 12, 224, 224),
        "vision.dino": (1, 512, 1024),
        "vision.siglip": (1, 512, 1152),
        "vision.projected": (1, 512, 896),
    },
    "llm.safetensors": {
        "input.input_ids": (1, 56),
        "llm.inputs_embeds": (1, 633, 896),
        "llm.attention_mask": (1, 633),
        **{f"llm.hidden.{i:02d}": (1, 633, 896) for i in range(25)},
    },
    "policy.safetensors": {
        "input.proprio": (8,),
        "input.proprio_norm": (8,),
        "policy.input": (1, 25, 576, 896),
        **{f"policy.block.{i:02d}": (1, 8, 896) for i in range(24)},
        "action.normalized": (1, 8, 7),
        "action.final": (8, 7),
    },
}
FORMAT = {key: shape for keys in FILES.values() for key, shape in keys.items()}
EXACT = {"input.input_ids"}


def read(folder):
    """The folder's tensors by key, and the format problems found while reading them."""
    folder = Path(folder)
    tensors, problems = {}, []
    found = {path.name for path in folder.glob("*.safetensors")}
    for name in sorted(found - FILES.keys()):
        problems.append(f"{name}: not one of {', '.join(FILES)}")
    for name, keys in FILES.items():
        if name not in found:
            problems.append(f"{name}: missing")
            continue
        with safe_open(str(folder / name), "np") as f:
            stored = set(f.keys())
            for key in sorted(keys.keys() - stored):
                problems.append(f"{name}: {key} missing")
            for key in sorted(stored - keys.keys()):
                problems.append(f"{name}: {key} does not belong in this file")
            for key in sorted(stored & keys.keys()):
                dtype = f.get_slice(key).get_dtype()
                value = tensors[key] = f.get_tensor(key)
                if dtype != "F32":
                    problems.append(f"{name}: {key} is {dtype}, not F32")
                if value.shape != keys[key]:
                    problems.append(
                        f"{name}: {key} shape {list(value.shape)}, format {list(keys[key])}"
                    )
                elif not np.isfinite(value).all():
                    problems.append(f"{name}: {key} has NaN or Inf")
    return tensors, problems


def check(folder):
    tensors, problems = read(folder)
    for problem in problems:
        print(f"[FORMAT] {problem}")
    verdict = "follows the format" if not problems else f"{len(problems)} format problems"
    print(f"{folder}: {len(tensors)} tensors, {verdict}")
    return tensors, not problems


def compare(a, b):
    failed = 0
    for key in FORMAT:
        if key not in a or key not in b:
            continue
        x, y = a[key].astype(np.float64).ravel(), b[key].astype(np.float64).ravel()
        if x.size != y.size:
            failed += 1
            print(f"[FAIL] {key}  sizes {x.size} and {y.size}")
            continue
        norm = math.sqrt(float(x @ x) * float(y @ y))
        cosine = float(x @ y) / norm if norm else float(np.array_equal(x, y))
        error = np.abs(x - y)
        ok = np.array_equal(x, y) if key in EXACT else cosine >= MIN_COSINE
        failed += not ok
        print(
            f"[{'PASS' if ok else 'FAIL'}] {key:20s} cos={cosine:.9f}  "
            f"maxAbs={error.max():.1e}  meanAbs={error.mean():.1e}"
        )
    compared = len(FORMAT.keys() & a.keys() & b.keys())
    print(f"{compared - failed} of {compared} pass (cosine >= {MIN_COSINE}, token ids equal)")
    return not failed


def main():
    folders = sys.argv[1:]
    if len(folders) not in (1, 2):
        sys.exit(__doc__)
    results = [check(folder) for folder in folders]
    ok = all(valid for _, valid in results)
    if len(results) == 2:
        print()
        ok = compare(results[0][0], results[1][0]) and ok
    sys.exit(not ok)


if __name__ == "__main__":
    main()
