# app.py

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys


# Workaround for PyTorch 2.9+ on Windows (WinError 1114 in PyInstaller bundles):
# Register torch/lib, preload c10.dll, and import torch before yaml/PIL/other libs.
_meipass = getattr(sys, "_MEIPASS", None)
if sys.platform == "win32" and _meipass:
    _torch_lib = Path(_meipass) / "torch" / "lib"
    if _torch_lib.is_dir():
        os.add_dll_directory(str(_torch_lib))
        _c10_dll = _torch_lib / "c10.dll"
        if _c10_dll.is_file():
            try:
                ctypes.CDLL(str(_c10_dll))
            except OSError:
                pass

import torch  # noqa: E402, F401

import argparse  # noqa: E402

from config.config_manager import ConfigError, ConfigManager  # noqa: E402
from config.log_manager import get_logger, setup_logging  # noqa: E402
from core.model_manager import ModelError  # noqa: E402
from core.resizer import ImageResizer, ResizeError  # noqa: E402
from core.upscaler import UpscaleCancelledError, UpscaleError  # noqa: E402

__version__ = "1.0.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="img_resizer",
        description="Local AI image upscaler and resizer (Real-ESRGAN + Pillow).",
    )
    parser.add_argument(
        "input_image",
        help="Path to the input image (resolved from current working directory).",
    )

    size_group = parser.add_mutually_exclusive_group()
    size_group.add_argument(
        "-t",
        "--target",
        default=None,
        help="Target size/preset: e.g. 4k, 2k, 1080p, 1600, 2x, 0.5x (default: from config).",
    )
    size_group.add_argument(
        "-s",
        "--scale",
        type=float,
        default=None,
        help="Explicit numeric scale multiplier: e.g. 2, 4, 0.5.",
    )

    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Explicit output file path (overrides prefix/suffix naming).",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=["same", "png", "jpg", "webp"],
        default=None,
        help="Output image format (default: from config).",
    )
    parser.add_argument(
        "-d",
        "--device",
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="Compute device override (default: from config).",
    )
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force enable/disable FP16 on CUDA (--fp16 or --no-fp16).",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Overwrite existing output file instead of auto-incrementing.",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="Optional path to a custom img_resizer_config.yaml file.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        config_path = Path(args.config) if args.config else None
        config = ConfigManager(config_path=config_path).load()
    except KeyboardInterrupt:
        if sys.stderr is not None:
            print("\n[WARNING] Cancelled by user (Ctrl+C).", file=sys.stderr)
        return 130
    except ConfigError as exc:
        if sys.stderr is not None:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    setup_logging(config, verbose=args.verbose)
    logger = get_logger(__name__)

    resizer: ImageResizer | None = None
    try:
        resizer = ImageResizer(config)
        result = resizer.resize_image(
            input_path=args.input_image,
            output_path=args.output,
            target=args.target,
            scale=args.scale,
            device_override=args.device,
            fp16_override=args.fp16,
            output_format=args.format,
            overwrite=args.overwrite,
        )
        logger.info(
            "Done: %dx%d -> %dx%d | Device: %s | Output: %s",
            result.original_size[0],
            result.original_size[1],
            result.final_size[0],
            result.final_size[1],
            result.device_name,
            result.output_path,
        )
        return 0

    except KeyboardInterrupt:
        if resizer is not None:
            resizer.model_manager.clear_cache()
        logger.warning("Cancelled by user (Ctrl+C).")
        return 130
    except UpscaleCancelledError:
        if resizer is not None:
            resizer.model_manager.clear_cache()
        logger.warning("Operation cancelled.")
        return 130
    except (ModelError, UpscaleError, ResizeError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception:
        logger.exception("Unexpected error while processing '%s'.", args.input_image)
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        if sys.stderr is not None:
            print("\n[WARNING] Cancelled by user (Ctrl+C).", file=sys.stderr)
        sys.exit(130)
