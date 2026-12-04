# core/upscaler.py

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable
import warnings

import numpy as np
from PIL import Image
from spandrel import ImageModelDescriptor
import torch
import torch.nn.functional as F

from config.config_manager import AppConfig
from config.log_manager import get_logger
from core.model_manager import ModelManager


logger = get_logger(__name__)


class UpscaleError(Exception):
    """Raised when AI upscaling fails."""


class UpscaleCancelledError(UpscaleError):
    """Raised when upscaling is cancelled via cancel_check."""


@dataclass(frozen=True)
class ComputeContext:
    device: torch.device
    use_fp16: bool
    device_name: str


def _is_cuda_available() -> bool:
    """Check CUDA availability without emitting PyTorch's CPU-machine UserWarning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*cudaGetDeviceCount\(\).*",
            category=UserWarning,
        )
        return torch.cuda.is_available()


def resolve_compute_context(
    config: AppConfig,
    device_override: str | None = None,
    fp16_override: bool | None = None,
) -> ComputeContext:
    """Resolve target torch device and precision from config/overrides."""
    mode = (device_override or config.device.mode).strip().lower()
    if mode not in {"auto", "cuda", "cpu"}:
        raise UpscaleError(
            f"Invalid device mode '{mode}'. Must be 'auto', 'cuda', or 'cpu'."
        )

    cuda_available = _is_cuda_available()

    if mode == "cuda":
        if not cuda_available:
            raise UpscaleError(
                "Device mode is set to 'cuda', but CUDA is not available on this machine."
            )
        device = torch.device("cuda")
    elif mode == "auto":
        if cuda_available:
            device = torch.device("cuda")
        else:
            logger.info("CUDA GPU not detected; falling back to CPU.")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    requested_fp16 = (
        config.device.use_fp16 if fp16_override is None else fp16_override
    )

    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(0)
        use_fp16 = bool(requested_fp16)
    else:
        device_name = "CPU"
        if requested_fp16:
            logger.debug("FP16 is not supported on CPU; using FP32.")
        use_fp16 = False

    precision_label = "FP16" if use_fp16 else "FP32"
    logger.info("Compute device: %s (%s)", device_name, precision_label)

    return ComputeContext(
        device=device,
        use_fp16=use_fp16,
        device_name=device_name,
    )


class ImageUpscaler:
    """Runs tiled AI super-resolution on Pillow images using ModelManager."""

    def __init__(
        self,
        config: AppConfig,
        model_manager: ModelManager | None = None,
    ) -> None:
        self.config = config
        self.model_manager = model_manager or ModelManager(config)

    def upscale(
        self,
        image: Image.Image,
        model_scale: int,
        context: ComputeContext | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Image.Image:
        """Upscale a Pillow image by 2x or 4x using the configured AI model."""
        if model_scale not in {2, 4}:
            raise UpscaleError(
                f"Unsupported AI upscale factor '{model_scale}'. Expected 2 or 4."
            )

        if cancel_check and cancel_check():
            raise UpscaleCancelledError("Upscaling cancelled.")

        ctx = context or resolve_compute_context(self.config)
        descriptor = self.model_manager.load_model(
            scale=model_scale,
            device=ctx.device,
            use_fp16=ctx.use_fp16,
        )

        rgb_image, alpha_channel = self._extract_rgb_and_alpha(image)
        input_tensor = self._pil_to_tensor(rgb_image)

        output_tensor = self._run_tiled_inference(
            tensor=input_tensor,
            descriptor=descriptor,
            device=ctx.device,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )

        upscaled_rgb = self._tensor_to_pil(output_tensor)

        if alpha_channel is not None:
            resample = self._get_pil_resample()
            upscaled_alpha = alpha_channel.resize(upscaled_rgb.size, resample=resample)
            upscaled_rgb.putalpha(upscaled_alpha)

        return upscaled_rgb

    def _extract_rgb_and_alpha(
        self, image: Image.Image
    ) -> tuple[Image.Image, Image.Image | None]:
        has_alpha = image.mode in {"RGBA", "LA", "PA"} or (
            image.mode == "P" and "transparency" in image.info
        )

        if has_alpha:
            rgba = image.convert("RGBA")
            if self.config.resize.preserve_alpha:
                return rgba.convert("RGB"), rgba.getchannel("A")
            logger.debug("preserve_alpha is false; dropping alpha channel.")
            return rgba.convert("RGB"), None

        if image.mode != "RGB":
            return image.convert("RGB"), None

        return image, None

    def _get_pil_resample(self) -> Image.Resampling:
        if self.config.resize.downscale_filter == "bicubic":
            return Image.Resampling.BICUBIC
        return Image.Resampling.LANCZOS

    @staticmethod
    def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.float32) / 255.0
        # HWC -> NCHW
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()

    @staticmethod
    def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
        clipped = tensor.squeeze(0).clamp(0.0, 1.0)
        arr = (clipped * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()
        return Image.fromarray(arr, mode="RGB")

    def _run_tiled_inference(
        self,
        tensor: torch.Tensor,
        descriptor: ImageModelDescriptor,
        device: torch.device,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> torch.Tensor:
        _, channels, height, width = tensor.shape
        scale = descriptor.scale
        tile_size = self.config.device.tile_size
        tile_pad = self.config.device.tile_pad

        model_dtype = next(descriptor.model.parameters()).dtype
        size_req = getattr(descriptor, "size_requirements", None)
        multiple_of = max(1, int(getattr(size_req, "multiple_of", 1) or 1))
        min_size = max(0, int(getattr(size_req, "minimum", 0) or 0))

        # Single-pass if tiling is disabled or image already fits inside one tile
        if tile_size <= 0 or (width <= tile_size and height <= tile_size):
            if cancel_check and cancel_check():
                raise UpscaleCancelledError("Upscaling cancelled.")

            logger.info(
                "Running single-pass %dx AI inference on %dx%d image...",
                scale,
                width,
                height,
            )
            if progress_callback:
                progress_callback(0, 1)
            t0 = time.perf_counter()
            result = self._infer_patch(
                patch=tensor,
                descriptor=descriptor,
                device=device,
                model_dtype=model_dtype,
                scale=scale,
                multiple_of=multiple_of,
                min_size=min_size,
            )
            elapsed = time.perf_counter() - t0
            logger.info("Tile 1/1 (100%%) complete in %.1fs", elapsed)
            if progress_callback:
                progress_callback(1, 1)
            return result

        out_height = height * scale
        out_width = width * scale
        output_tensor = torch.zeros(
            (1, channels, out_height, out_width),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )

        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)
        total_tiles = tiles_x * tiles_y

        logger.info(
            "Running tiled %dx AI inference on %dx%d (%d tiles, tile_size=%d, tile_pad=%d)...",
            scale,
            width,
            height,
            total_tiles,
            tile_size,
            tile_pad,
        )
        if progress_callback:
            progress_callback(0, total_tiles)

        inference_start = time.perf_counter()
        tile_index = 0

        for y in range(tiles_y):
            for x in range(tiles_x):
                if cancel_check and cancel_check():
                    raise UpscaleCancelledError("Upscaling cancelled.")

                tile_index += 1
                tile_start = time.perf_counter()

                ofs_x = x * tile_size
                ofs_y = y * tile_size

                in_start_x = ofs_x
                in_end_x = min(ofs_x + tile_size, width)
                in_start_y = ofs_y
                in_end_y = min(ofs_y + tile_size, height)

                in_start_x_pad = max(in_start_x - tile_pad, 0)
                in_end_x_pad = min(in_end_x + tile_pad, width)
                in_start_y_pad = max(in_start_y - tile_pad, 0)
                in_end_y_pad = min(in_end_y + tile_pad, height)

                input_tile = tensor[
                    :,
                    :,
                    in_start_y_pad:in_end_y_pad,
                    in_start_x_pad:in_end_x_pad,
                ]

                output_tile = self._infer_patch(
                    patch=input_tile,
                    descriptor=descriptor,
                    device=device,
                    model_dtype=model_dtype,
                    scale=scale,
                    multiple_of=multiple_of,
                    min_size=min_size,
                )

                out_start_x_tile = (in_start_x - in_start_x_pad) * scale
                out_end_x_tile = out_start_x_tile + (in_end_x - in_start_x) * scale
                out_start_y_tile = (in_start_y - in_start_y_pad) * scale
                out_end_y_tile = out_start_y_tile + (in_end_y - in_start_y) * scale

                out_start_x = in_start_x * scale
                out_end_x = in_end_x * scale
                out_start_y = in_start_y * scale
                out_end_y = in_end_y * scale

                output_tensor[
                    :, :, out_start_y:out_end_y, out_start_x:out_end_x
                ] = output_tile[
                    :,
                    :,
                    out_start_y_tile:out_end_y_tile,
                    out_start_x_tile:out_end_x_tile,
                ]

                tile_elapsed = time.perf_counter() - tile_start
                total_elapsed = time.perf_counter() - inference_start
                pct = int((tile_index * 100) / total_tiles)

                if tile_index < total_tiles:
                    eta = (total_elapsed / tile_index) * (total_tiles - tile_index)
                    logger.info(
                        "Tile %d/%d (%d%%) complete in %.1fs | elapsed: %.1fs | ETA: ~%.1fs",
                        tile_index,
                        total_tiles,
                        pct,
                        tile_elapsed,
                        total_elapsed,
                        eta,
                    )
                else:
                    logger.info(
                        "Tile %d/%d (100%%) complete in %.1fs | total inference: %.1fs",
                        tile_index,
                        total_tiles,
                        tile_elapsed,
                        total_elapsed,
                    )

                if progress_callback:
                    progress_callback(tile_index, total_tiles)

        return output_tensor

    @staticmethod
    def _infer_patch(
        patch: torch.Tensor,
        descriptor: ImageModelDescriptor,
        device: torch.device,
        model_dtype: torch.dtype,
        scale: int,
        multiple_of: int,
        min_size: int,
    ) -> torch.Tensor:
        _, _, h, w = patch.shape

        target_h = max(h, min_size)
        target_w = max(w, min_size)
        if multiple_of > 1:
            if target_h % multiple_of != 0:
                target_h += multiple_of - (target_h % multiple_of)
            if target_w % multiple_of != 0:
                target_w += multiple_of - (target_w % multiple_of)

        pad_bottom = target_h - h
        pad_right = target_w - w

        try:
            gpu_patch = patch.to(device=device, dtype=model_dtype, non_blocking=False)
            if pad_right > 0 or pad_bottom > 0:
                gpu_patch = F.pad(
                    gpu_patch,
                    (0, pad_right, 0, pad_bottom),
                    mode="replicate",
                )

            with torch.inference_mode():
                out_patch = descriptor(gpu_patch)

            if pad_right > 0 or pad_bottom > 0:
                out_patch = out_patch[:, :, : h * scale, : w * scale]

            return out_patch.detach().to(device="cpu", dtype=torch.float32)

        except KeyboardInterrupt:
            if _is_cuda_available():
                torch.cuda.empty_cache()
            raise
        except torch.cuda.OutOfMemoryError as exc:
            if _is_cuda_available():
                torch.cuda.empty_cache()
            raise UpscaleError(
                "CUDA out of memory during AI upscaling. "
                "Try reducing device.tile_size (e.g. 256) in img_resizer_config.yaml."
            ) from exc
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and _is_cuda_available():
                torch.cuda.empty_cache()
                raise UpscaleError(
                    "GPU out of memory during AI upscaling. "
                    "Try reducing device.tile_size (e.g. 256) in img_resizer_config.yaml."
                ) from exc
            raise UpscaleError(f"Inference failed: {exc}") from exc
