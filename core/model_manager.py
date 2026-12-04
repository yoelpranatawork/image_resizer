# core/model_manager.py

from __future__ import annotations

from pathlib import Path
import shutil
import ssl
import urllib.error
import urllib.request
import warnings

from spandrel import ImageModelDescriptor, ModelLoader
import torch

from config.config_manager import AppConfig
from config.log_manager import get_logger


logger = get_logger(__name__)

MIN_VALID_MODEL_BYTES = 1 * 1024 * 1024  # 1 MB sanity threshold


class ModelError(Exception):
    """Raised when a super-resolution model cannot be obtained or loaded."""


class ModelManager:
    """Manages downloading, caching, and loading Real-ESRGAN models via spandrel."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._cache: dict[tuple[int, str, torch.dtype], ImageModelDescriptor] = {}

    def get_model_filename(self, scale: int) -> str:
        if scale == 2:
            return self.config.models.x2_filename
        if scale == 4:
            return self.config.models.x4_filename
        raise ModelError(f"Unsupported AI model scale '{scale}x'. Expected 2 or 4.")

    def get_model_url(self, scale: int) -> str:
        if scale == 2:
            return self.config.models.x2_url
        if scale == 4:
            return self.config.models.x4_url
        raise ModelError(f"Unsupported AI model scale '{scale}x'. Expected 2 or 4.")

    def get_model_path(self, scale: int) -> Path:
        filename = self.get_model_filename(scale)
        return self.config.models_path / filename

    def ensure_model_file(self, scale: int) -> Path:
        model_path = self.get_model_path(scale)

        if model_path.exists():
            size = model_path.stat().st_size
            if size >= MIN_VALID_MODEL_BYTES:
                return model_path
            logger.warning(
                "Existing model '%s' appears incomplete (%d bytes); re-downloading.",
                model_path,
                size,
            )

        if not self.config.models.auto_download:
            raise ModelError(
                f"Model file not found at '{model_path}' and models.auto_download is false. "
                "Place the .pth file manually or set auto_download: true in config."
            )

        url = self.get_model_url(scale)
        if not url:
            raise ModelError(
                f"Model file '{model_path}' is missing and models.x{scale}_url is empty in config."
            )

        self._download_file(url, model_path)
        return model_path

    def load_model(
        self,
        scale: int,
        device: torch.device,
        use_fp16: bool = False,
    ) -> ImageModelDescriptor:
        target_dtype = (
            torch.float16
            if (device.type == "cuda" and use_fp16)
            else torch.float32
        )
        cache_key = (scale, str(device), target_dtype)

        if cache_key in self._cache:
            return self._cache[cache_key]

        model_path = self.ensure_model_file(scale)
        logger.info("Loading %dx model from: %s", scale, model_path)

        try:
            loader = ModelLoader(device=torch.device("cpu"))
            descriptor = loader.load_from_file(model_path)
        except Exception as exc:
            raise ModelError(
                f"Failed to load model weights from '{model_path}': {exc}"
            ) from exc

        if not isinstance(descriptor, ImageModelDescriptor):
            raise ModelError(
                f"Model '{model_path}' is not an image-to-image super-resolution model."
            )

        if descriptor.scale != scale:
            raise ModelError(
                f"Expected a {scale}x model at '{model_path}', "
                f"but loaded model has scale {descriptor.scale}x."
            )

        if target_dtype == torch.float16 and not descriptor.supports_half:
            logger.warning(
                "Model '%s' does not support FP16; falling back to FP32.",
                model_path.name,
            )
            target_dtype = torch.float32

        descriptor = descriptor.to(device=device, dtype=target_dtype)
        descriptor.eval()

        final_key = (scale, str(device), target_dtype)
        self._cache[final_key] = descriptor

        logger.debug(
            "Model ready: arch=%s scale=%dx device=%s dtype=%s",
            descriptor.architecture.name,
            descriptor.scale,
            device,
            target_dtype,
        )
        return descriptor

    def clear_cache(self) -> None:
        self._cache.clear()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*cudaGetDeviceCount\(\).*",
                category=UserWarning,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _download_file(self, url: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_path = destination.with_suffix(destination.suffix + ".part")
        downloaded_ok = False

        logger.info("Downloading model '%s' from %s ...", destination.name, url)

        request = urllib.request.Request(
            url,
            headers={"User-Agent": "imgresizer/1.0"},
        )
        ssl_context = ssl.create_default_context()

        try:
            with urllib.request.urlopen(
                request, timeout=60, context=ssl_context
            ) as response:
                total_header = response.headers.get("Content-Length")
                total_bytes = (
                    int(total_header)
                    if total_header and total_header.isdigit()
                    else 0
                )
                downloaded = 0
                next_log_pct = 20
                chunk_size = 256 * 1024  # 256 KB

                with temp_path.open("wb") as out_file:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        out_file.write(chunk)
                        downloaded += len(chunk)

                        if total_bytes > 0:
                            pct = int((downloaded * 100) / total_bytes)
                            if pct >= next_log_pct:
                                logger.info(
                                    "Downloading %s: %d%% (%.1f / %.1f MB)",
                                    destination.name,
                                    min(pct, 100),
                                    downloaded / (1024 * 1024),
                                    total_bytes / (1024 * 1024),
                                )
                                next_log_pct += 20

            if not temp_path.exists() or temp_path.stat().st_size < MIN_VALID_MODEL_BYTES:
                raise ModelError(
                    f"Downloaded file for '{destination.name}' is unexpectedly small or empty."
                )

            shutil.move(str(temp_path), str(destination))
            downloaded_ok = True
            logger.info("Model downloaded successfully: %s", destination)

        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise ModelError(
                f"Failed to download model from '{url}': {exc}"
            ) from exc
        finally:
            if not downloaded_ok and temp_path.exists():
                temp_path.unlink(missing_ok=True)
