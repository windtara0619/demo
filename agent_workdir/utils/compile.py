"""
Compile all CUDA + C++ sources in the workspace into cuda_extension.so.

Called by compile.sh which wraps it with timing output.
Returns exit code 0 on success, 1 on failure.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def find_sources(root: Path) -> list[str]:
    """Collect all .cu and .cpp files in root and root/kernels/."""
    patterns = list(root.glob("*.cu")) + list(root.glob("*.cpp"))
    patterns += list((root / "kernels").glob("*.cu"))
    patterns += list((root / "kernels").glob("*.cpp"))
    # Deduplicate and sort for reproducibility
    return sorted({str(p.resolve()) for p in patterns})


def compile_kernels(root: Path | None = None) -> int:
    """Compile the CUDA extension and copy the .so to the workspace root."""
    if root is None:
        root = Path(__file__).resolve().parent.parent  # agent_workdir/

    sources = find_sources(root)
    if not sources:
        print("[ERROR] No .cu or .cpp source files found.", file=sys.stderr)
        return 1

    print(f"[INFO] Sources: {sources}")

    build_dir = root / "build" / "forced_compile"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)

    try:
        import torch
        from torch.utils.cpp_extension import load

        ext = load(
            name="cuda_extension",
            sources=sources,
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
            build_directory=str(build_dir),
            verbose=True,
        )
    except Exception as exc:
        print(f"[ERROR] Compilation failed: {exc}", file=sys.stderr)
        return 1

    # Copy .so to workspace root
    so_files = list(build_dir.glob("*.so"))
    if so_files:
        dest = root / "cuda_extension.so"
        shutil.copy(so_files[0], dest)
        print(f"[SUCCESS] Extension built: {dest}")
    else:
        print("[WARNING] Compilation succeeded but no .so found in build dir.")

    return 0


def main() -> None:
    sys.exit(compile_kernels())


if __name__ == "__main__":
    main()
