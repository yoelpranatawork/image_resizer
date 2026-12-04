# core/resizer.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Callable

from PIL import Image, ImageOps

from config.config_manager import AppConfig
from config.log_manager import get_logger
from core.model_manager import ModelManager
from core.upscaler import (
    ComputeContext,
    ImageUpscaler,
    UpscaleCancelledError,
    resolve_compute_context,
)


logger = get_logger(__name__)

TARGET_PRESETS: dict[str, int] = {
    "hd": 1280,
    "720p": 1280,
    "fhd": 1920,
    "1080p": 1920,
    "2k": 2048,
    "4k": 4096,
    "8k": 8192,
}

SUPPORTED_OUTPUT_FORMATS: dict[str, tuple[str, str]] = {
    "png": (".png", "PNG"),
    "jpg": (".jpg", "JPEG"),
    "jpeg": (".jpg", "JPEG"),
    "webp": (".webp", "WEBP"),
}

EXTENSION_TO_PIL_FORMAT: dict[str, str] = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


class ResizeError(Exception):
    """Raised when image validation, planning, or saving fails."""


@dataclass(frozen=True)
class ResizeResult:
    input_path: Path
    output_path: Path
    original_size: tuple[int, int]
    final_size: tuple[int, int]
    ai_passes: list[int]
    device_name: str
    use_fp16: bool
    elapsed_seconds: float


class ImageResizer:
    """High-level image resizing pipeline combining AI upscaling and Pillow resampling."""

    def __init__(
        self,
        config: AppConfig,
        model_manager: ModelManager | None = None,
        upscaler: ImageUpscaler | None = None,
    ) -> None:
        self.config = config
        self.model_manager = model_manager or ModelManager(config)
        self.upscaler = upscaler or ImageUpscaler(config, self.model_manager)

    def resize_image(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        target: str | None = None,
        scale: float | None = None,
        device_override: str | None = None,
        fp16_override: bool | None = None,
        output_format: str | None = None,
        overwrite: bool | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ResizeResult:
        """Load, resize (AI upscale and/or Pillow resample), and save an image."""
        start_time = time.perf_counter()

        src_path = Path(input_path).expanduser().resolve()
        if not src_path.exists():
            raise ResizeError(f"Input image not found: '{src_path}'")
        if not src_path.is_file():
            raise ResizeError(f"Input path is not a file: '{src_path}'")

        max_dim = self.config.resize.max_dimension
        if max_dim > 8192 and Image.MAX_IMAGE_PIXELS is not None:
            needed_pixels = max_dim * max_dim * 2
            if needed_pixels > Image.MAX_IMAGE_PIXELS:
                Image.MAX_IMAGE_PIXELS = needed_pixels

        image = self._open_image(src_path)
        orig_w, orig_h = image.size

        target_w, target_h = self.compute_target_dimensions(
            orig_w=orig_w,
            orig_h=orig_h,
            target=target,
            scale=scale,
        )

        self._validate_max_dimension(target_w, target_h)

        ai_passes = self.plan_ai_passes(orig_w, orig_h, target_w, target_h)

        logger.info(
            "Processing '%s': %dx%d -> %dx%d (AI passes: %s)",
            src_path.name,
            orig_w,
            orig_h,
            target_w,
            target_h,
            " -> ".join(f"{s}x" for s in ai_passes) if ai_passes else "none (Pillow)",
        )

        device_name = "CPU (Pillow)"
        used_fp16 = False

        current_image = image
        if ai_passes:
            ctx: ComputeContext = resolve_compute_context(
                self.config,
                device_override=device_override,
                fp16_override=fp16_override,
            )
            device_name = ctx.device_name
            used_fp16 = ctx.use_fp16

            for pass_idx, pass_scale in enumerate(ai_passes, start=1):
                if cancel_check and cancel_check():
                    raise UpscaleCancelledError("Resizing cancelled.")
                if len(ai_passes) > 1:
                    logger.info(
                        "Running AI pass %d/%d (%dx)...",
                        pass_idx,
                        len(ai_passes),
                        pass_scale,
                    )
                current_image = self.upscaler.upscale(
                    image=current_image,
                    model_scale=pass_scale,
                    context=ctx,
                    progress_callback=progress_callback,
                    cancel_check=cancel_check,
                )

        if cancel_check and cancel_check():
            raise UpscaleCancelledError("Resizing cancelled.")

        if current_image.size != (target_w, target_h):
            resample = self._get_pil_resample()
            logger.debug(
                "Resampling %dx%d -> %dx%d using %s",
                current_image.width,
                current_image.height,
                target_w,
                target_h,
                self.config.resize.downscale_filter,
            )
            current_image = current_image.resize(
                (target_w, target_h),
                resample=resample,
            )

        dst_path, pil_format = self._resolve_output_destination(
            src_path=src_path,
            final_size=current_image.size,
            explicit_output=output_path,
            output_format=output_format,
            overwrite=overwrite,
        )

        self._save_image(current_image, dst_path, pil_format)

        elapsed = time.perf_counter() - start_time
        logger.info("Saved result: %s (%.2fs)", dst_path, elapsed)

        return ResizeResult(
            input_path=src_path,
            output_path=dst_path,
            original_size=(orig_w, orig_h),
            final_size=current_image.size,
            ai_passes=ai_passes,
            device_name=device_name,
            use_fp16=used_fp16,
            elapsed_seconds=elapsed,
        )

    def compute_target_dimensions(
        self,
        orig_w: int,
        orig_h: int,
        target: str | None = None,
        scale: float | None = None,
    ) -> tuple[int, int]:
        """Compute aspect-ratio-preserving (width, height) from target or scale."""
        if scale is not None and target is not None:
            raise ResizeError("Specify either 'target' or 'scale', not both.")

        if scale is not None:
            if scale <= 0:
                raise ResizeError(f"Scale must be positive, got {scale}.")
            return (
                max(1, round(orig_w * scale)),
                max(1, round(orig_h * scale)),
            )

        effective_target = (
            self.config.resize.default_target if target is None else target
        )
        raw = str(effective_target).strip().lower()
        if not raw:
            raise ResizeError("Resize target cannot be empty.")

        if raw in TARGET_PRESETS:
            return self._fit_long_edge(orig_w, orig_h, TARGET_PRESETS[raw])

        # Explicit scale suffix like "2x", "4x", "0.5x"
        scale_match = re.fullmatch(r"(\d+(?:\.\d+)?)x", raw)
        if scale_match:
            factor = float(scale_match.group(1))
            if factor <= 0:
                raise ResizeError(f"Scale factor must be positive, got '{raw}'.")
            return (
                max(1, round(orig_w * factor)),
                max(1, round(orig_h * factor)),
            )

        # Explicit pixel suffix like "1600px"
        px_match = re.fullmatch(r"(\d+)px", raw)
        if px_match:
            long_edge = int(px_match.group(1))
            if long_edge <= 0:
                raise ResizeError(f"Target pixel size must be > 0, got '{raw}'.")
            return self._fit_long_edge(orig_w, orig_h, long_edge)

        # Bare number: integer >= 16 treated as pixel long edge; smaller float as scale
        try:
            numeric = float(raw)
        except ValueError as exc:
            raise ResizeError(
                f"Unrecognized target '{effective_target}'. "
                "Use presets ('4k', '2k', '1080p'), pixels ('1600'), or scale ('2x', '0.5x')."
            ) from exc

        if numeric <= 0:
            raise ResizeError(f"Target value must be positive, got '{effective_target}'.")

        if "." not in raw and numeric >= 16:
            return self._fit_long_edge(orig_w, orig_h, int(numeric))

        return (
            max(1, round(orig_w * numeric)),
            max(1, round(orig_h * numeric)),
        )

    @staticmethod
    def _fit_long_edge(orig_w: int, orig_h: int, target_long_edge: int) -> tuple[int, int]:
        if target_long_edge <= 0:
            raise ResizeError("Target long edge must be positive.")

        if orig_w >= orig_h:
            new_w = target_long_edge
            new_h = max(1, round(orig_h * (target_long_edge / orig_w)))
        else:
            new_h = target_long_edge
            new_w = max(1, round(orig_w * (target_long_edge / orig_h)))
        return new_w, new_h

    def _validate_max_dimension(self, width: int, height: int) -> None:
        max_dim = self.config.resize.max_dimension
        if max(width, height) > max_dim:
            raise ResizeError(
                f"Target resolution {width}x{height} exceeds max_dimension ({max_dim}). "
                "Update resize.max_dimension in img_resizer_config.yaml to allow larger sizes."
            )

    @staticmethod
    def plan_ai_passes(
        orig_w: int,
        orig_h: int,
        target_w: int,
        target_h: int,
    ) -> list[int]:
        """Choose minimal 2x/4x AI passes so total AI scale >= required upscale factor."""
        required_scale = max(target_w / orig_w, target_h / orig_h)
        if required_scale <= 1.0 + 1e-6:
            return []

        passes: list[int] = []
        accumulated = 1.0

        while accumulated < required_scale - 1e-6:
            remaining = required_scale / accumulated
            if remaining <= 2.0 + 1e-6:
                passes.append(2)
                accumulated *= 2.0
            else:
                passes.append(4)
                accumulated *= 4.0

        return passes

    def _get_pil_resample(self) -> Image.Resampling:
        if self.config.resize.downscale_filter == "bicubic":
            return Image.Resampling.BICUBIC
        return Image.Resampling.LANCZOS

    @staticmethod
    def _open_image(path: Path) -> Image.Image:
        try:
            with Image.open(path) as img:
                transposed = ImageOps.exif_transpose(img)
                transposed.load()
                return transposed
        except OSError as exc:
            raise ResizeError(f"Failed to open image '{path}': {exc}") from exc

    def _resolve_output_destination(
        self,
        src_path: Path,
        final_size: tuple[int, int],
        explicit_output: str | Path | None,
        output_format: str | None,
        overwrite: bool | None,
    ) -> tuple[Path, str]:
        allow_overwrite = (
            self.config.output.overwrite if overwrite is None else overwrite
        )

        if explicit_output is not None:
            dst = Path(explicit_output).expanduser().resolve()
            ext = dst.suffix.lower()
            if output_format and output_format.lower() != "same":
                fmt_key = output_format.lower()
                if fmt_key not in SUPPORTED_OUTPUT_FORMATS:
                    raise ResizeError(f"Unsupported output format '{output_format}'.")
                ext, pil_format = SUPPORTED_OUTPUT_FORMATS[fmt_key]
                dst = dst.with_suffix(ext)
            else:
                pil_format = EXTENSION_TO_PIL_FORMAT.get(ext, "PNG")
                if not ext:
                    dst = dst.with_suffix(".png")
                    pil_format = "PNG"

            if not allow_overwrite and dst.exists():
                dst = self._make_unique_path(dst)
            return dst, pil_format

        fmt_setting = (output_format or self.config.output.format).strip().lower()
        if fmt_setting == "same":
            ext = src_path.suffix.lower()
            pil_format = EXTENSION_TO_PIL_FORMAT.get(ext)
            if pil_format is None:
                ext = ".png"
                pil_format = "PNG"
        elif fmt_setting in SUPPORTED_OUTPUT_FORMATS:
            ext, pil_format = SUPPORTED_OUTPUT_FORMATS[fmt_setting]
        else:
            raise ResizeError(f"Unsupported output format '{fmt_setting}'.")

        stem_parts = f"{self.config.output.prefix}{src_path.stem}{self.config.output.suffix}"
        if self.config.output.include_dimensions:
            stem_parts = f"{stem_parts}_{final_size[0]}x{final_size[1]}"

        candidate = src_path.parent / f"{stem_parts}{ext}"

        if not allow_overwrite and candidate.exists():
            candidate = self._make_unique_path(candidate)

        return candidate, pil_format

    def _make_unique_path(self, path: Path) -> Path:
        digits = self.config.output.increment_digits
        parent = path.parent
        stem = path.stem
        ext = path.suffix

        counter = 1
        while True:
            suffix = f"{counter:0{digits}d}" if digits > 0 else str(counter)
            candidate = parent / f"{stem}_{suffix}{ext}"
            if not candidate.exists():
                return candidate
            counter += 1

    def _save_image(self, image: Image.Image, dst_path: Path, pil_format: str) -> None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        was_existing = dst_path.exists()
        image_to_save = image
        save_kwargs: dict[str, object] = {}

        if pil_format == "JPEG":
            if image_to_save.mode in {"RGBA", "LA", "PA"} or (
                image_to_save.mode == "P" and "transparency" in image_to_save.info
            ):
                rgba = image_to_save.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.getchannel("A"))
                image_to_save = background
            elif image_to_save.mode != "RGB":
                image_to_save = image_to_save.convert("RGB")
            save_kwargs["quality"] = self.config.output.jpeg_quality
        elif pil_format == "WEBP":
            save_kwargs["quality"] = self.config.output.jpeg_quality

        try:
            image_to_save.save(dst_path, format=pil_format, **save_kwargs)
        except KeyboardInterrupt:
            if not was_existing and dst_path.exists():
                dst_path.unlink(missing_ok=True)
            raise
        except OSError as exc:
            raise ResizeError(f"Failed to save output image '{dst_path}': {exc}") from exc
