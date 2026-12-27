"""Convert ONNX model weights in `models_dir` to FP16 for faster GPU inference and lower VRAM.

Requires `onnx` and `onnxconverter-common`:
    pip install onnx onnxconverter-common

Usage:
    python scripts/convert_onnx_fp16.py --models-dir C:/ATMCCTV/models --dry-run
    python scripts/convert_onnx_fp16.py --models-dir C:/ATMCCTV/models
    python scripts/convert_onnx_fp16.py --models-dir C:/ATMCCTV/models --in-place
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _is_fp16_input(model) -> bool:
    for inp in model.graph.input:
        t = inp.type.tensor_type.elem_type
        if t == 10:  # onnx.TensorProto.FLOAT16
            return True
    return False


def convert_file(src: Path, dst: Path, *, keep_io_types: bool = False) -> None:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(src))
    if _is_fp16_input(model):
        print(f"SKIP (already FP16): {src}")
        return
    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=keep_io_types)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model_fp16, str(dst))
    old_mb = src.stat().st_size / 1e6
    new_mb = dst.stat().st_size / 1e6
    print(f"OK: {src.name} -> {dst.name} ({old_mb:.1f} MB -> {new_mb:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert ONNX models to FP16.")
    ap.add_argument("--models-dir", type=Path, default=Path("C:/ATMCCTV/models"))
    ap.add_argument("--suffix", default="_fp16", help="Suffix for output files when not --in-place")
    ap.add_argument("--in-place", action="store_true", help="Overwrite original .onnx files (creates .fp32.bak)")
    ap.add_argument("--keep-io-types", action="store_true", help="Keep FP32 graph inputs/outputs")
    ap.add_argument("--dry-run", action="store_true", help="List .onnx files without converting")
    args = ap.parse_args()

    if not args.models_dir.exists():
        print(f"Models directory not found: {args.models_dir}")
        return 1

    files = sorted(
        p for p in args.models_dir.rglob("*.onnx") if not p.stem.endswith(args.suffix) and "trt_cache" not in p.parts
    )
    if not files:
        print(f"No .onnx files found in {args.models_dir}")
        return 0

    for src in files:
        if args.dry_run:
            print(f"WOULD CONVERT: {src}")
            continue
        if args.in_place:
            bak = src.with_suffix(".onnx.fp32.bak")
            if not bak.exists():
                bak.write_bytes(src.read_bytes())
            convert_file(src, src, keep_io_types=args.keep_io_types)
        else:
            dst = src.with_name(f"{src.stem}{args.suffix}{src.suffix}")
            convert_file(src, dst, keep_io_types=args.keep_io_types)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
