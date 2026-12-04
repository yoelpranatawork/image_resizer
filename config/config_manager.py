# config/config_manager.py

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any

import yaml

CONFIG_FILENAME = "img_resizer_config.yaml"

DEFAULT_X2_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.1/RealESRGAN_x2plus.pth"
)
DEFAULT_X4_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.1.0/RealESRGAN_x4plus.pth"
)

CONFIG_HEADER_COMMENT = """# ==============================================================================
# img_resizer Configuration File
# ==============================================================================
# All relative paths (models_dir, log_dir) are resolved relative to the folder
# containing app.py / img_resizer.exe (unless you provide an absolute path).
#
# [device]
#   mode      : Compute device to use.
#               Options: "auto" (use CUDA GPU if available, else CPU), "cuda", "cpu"
#   use_fp16  : Use half-precision (FP16) on CUDA GPUs to halve VRAM usage and
#               speed up processing. Automatically ignored (uses FP32) on CPU.
#               Options: true, false
#   tile_size : Tile size in pixels for AI upscaling (reduces VRAM usage).
#               Recommended: 512 (6GB+ VRAM), 256 (4GB VRAM), 0 (disable tiling)
#   tile_pad  : Overlap padding in pixels around each tile to prevent seams.
#               Recommended: 16 or 32
#
# [resize]
#   default_target   : Default resize target when no CLI target/scale flag is given.
#                      Presets  : "2k" (long edge 2048), "4k" (long edge 4096),
#                                 "1080p" (long edge 1920)
#                      Pixels   : e.g., "1600" (long edge 1600px, ratio preserved)
#                      Scale    : e.g., "2x", "4x", "0.5x"
#   max_dimension    : Maximum allowed output width or height in pixels.
#                      Default 4096 (4K cap for v1; raise e.g. to 8192 later).
#   downscale_filter : Resampling filter used when downscaling or fitting sizes.
#                      Options: "lanczos", "bicubic"
#   preserve_alpha   : Handle transparent images (RGBA) by AI-upscaling RGB and
#                      resizing the alpha channel cleanly.
#                      Options: true, false
#
# [output]
#   prefix             : Text added before the original filename (e.g., "out_").
#   suffix             : Text added after the original filename (e.g., "_result").
#   include_dimensions : Append final WxH to output name (e.g., img001_result_800x600.png).
#                        Options: true, false
#   format             : Output image format.
#                        Options: "same" (keep input format), "png", "jpg", "webp"
#   jpeg_quality       : Quality for JPG/WEBP output (1 to 100).
#   overwrite          : Overwrite existing output file if it already exists.
#                        Options: true, false
#   increment_digits   : Zero-padding width when overwrite is false and file exists.
#                        Example: 3 -> _001, _002 | 1 -> _1, _2
#
# [models]
#   models_dir    : Folder where pre-trained .pth model weights are stored.
#   auto_download : Automatically download missing model weights on first run.
#                   Options: true, false
#   x2_filename   : Filename for 2x super-resolution model.
#   x2_url        : Download URL for 2x model (used if file is missing).
#   x4_filename   : Filename for 4x super-resolution model.
#   x4_url        : Download URL for 4x model (used if file is missing).
#
# [logging]
#   level           : Logging verbosity.
#                     Options: "DEBUG", "INFO", "WARNING", "ERROR"
#   console_enabled : Print logs to console (automatically skipped if no console).
#                     Options: true, false
#   file_enabled    : Write logs to a rotating log file.
#                     Options: true, false
#   log_dir         : Folder for log file ("." = same folder as app.py / .exe).
#   log_filename    : Name of the log file (e.g., "img_resizer.log").
#   max_bytes       : Max size in bytes per log file before rotation (5242880 = 5 MB).
#   backup_count    : Number of rotated backup log files to keep.
# ==============================================================================
"""

DEFAULT_CONFIG: dict[str, Any] = {
    "device": {
        "mode": "auto",
        "use_fp16": True,
        "tile_size": 512,
        "tile_pad": 16,
    },
    "resize": {
        "default_target": "4k",
        "max_dimension": 4096,
        "downscale_filter": "lanczos",
        "preserve_alpha": True,
    },
    "output": {
        "prefix": "",
        "suffix": "_result",
        "include_dimensions": True,
        "format": "same",
        "jpeg_quality": 95,
        "overwrite": False,
        "increment_digits": 3,
    },
    "models": {
        "models_dir": "models",
        "auto_download": True,
        "x2_filename": "RealESRGAN_x2plus.pth",
        "x2_url": DEFAULT_X2_URL,
        "x4_filename": "RealESRGAN_x4plus.pth",
        "x4_url": DEFAULT_X4_URL,
    },
    "logging": {
        "level": "INFO",
        "console_enabled": True,
        "file_enabled": True,
        "log_dir": ".",
        "log_filename": "img_resizer.log",
        "max_bytes": 5242880,
        "backup_count": 3,
    },
}


class ConfigError(Exception):
    """Raised when configuration loading or validation fails."""


def get_app_root() -> Path:
    """Return the root folder beside img_resizer.exe (frozen) or app.py (dev)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resolve_app_path(path_value: str | Path, app_root: Path | None = None) -> Path:
    """Resolve a path relative to app_root unless it is already absolute."""
    root = app_root or get_app_root()
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return (root / candidate).resolve()


@dataclass
class DeviceConfig:
    mode: str = "auto"
    use_fp16: bool = True
    tile_size: int = 512
    tile_pad: int = 16


@dataclass
class ResizeConfig:
    default_target: str = "4k"
    max_dimension: int = 4096
    downscale_filter: str = "lanczos"
    preserve_alpha: bool = True


@dataclass
class OutputConfig:
    prefix: str = ""
    suffix: str = "_result"
    include_dimensions: bool = True
    format: str = "same"
    jpeg_quality: int = 95
    overwrite: bool = False
    increment_digits: int = 3


@dataclass
class ModelsConfig:
    models_dir: str = "models"
    auto_download: bool = True
    x2_filename: str = "RealESRGAN_x2plus.pth"
    x2_url: str = DEFAULT_X2_URL
    x4_filename: str = "RealESRGAN_x4plus.pth"
    x4_url: str = DEFAULT_X4_URL


@dataclass
class LoggingConfig:
    level: str = "INFO"
    console_enabled: bool = True
    file_enabled: bool = True
    log_dir: str = "."
    log_filename: str = "img_resizer.log"
    max_bytes: int = 5242880
    backup_count: int = 3


@dataclass
class AppConfig:
    app_root: Path
    config_path: Path
    device: DeviceConfig = field(default_factory=DeviceConfig)
    resize: ResizeConfig = field(default_factory=ResizeConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    was_created: bool = False
    added_keys: list[str] = field(default_factory=list)

    @property
    def models_path(self) -> Path:
        return resolve_app_path(self.models.models_dir, self.app_root)

    @property
    def log_dir_path(self) -> Path:
        return resolve_app_path(self.logging.log_dir, self.app_root)

    @property
    def log_file_path(self) -> Path:
        return self.log_dir_path / self.logging.log_filename


class ConfigManager:
    """Loads, validates, auto-creates, and repairs img_resizer_config.yaml."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.app_root = get_app_root()
        self.config_path = (
            config_path.resolve()
            if config_path is not None
            else self.app_root / CONFIG_FILENAME
        )

    def load(self) -> AppConfig:
        was_created = False
        added_keys: list[str] = []

        if not self.config_path.exists():
            merged_data = deepcopy(DEFAULT_CONFIG)
            self._write_yaml(merged_data)
            was_created = True
        else:
            raw_data = self._read_yaml()
            merged_data, added_keys = self._merge_with_defaults(
                DEFAULT_CONFIG, raw_data
            )
            if added_keys:
                self._write_yaml(merged_data)

        return self._build_app_config(
            merged_data,
            was_created=was_created,
            added_keys=added_keys,
        )

    def save(self, config: AppConfig) -> None:
        data = {
            "device": {
                "mode": config.device.mode,
                "use_fp16": config.device.use_fp16,
                "tile_size": config.device.tile_size,
                "tile_pad": config.device.tile_pad,
            },
            "resize": {
                "default_target": config.resize.default_target,
                "max_dimension": config.resize.max_dimension,
                "downscale_filter": config.resize.downscale_filter,
                "preserve_alpha": config.resize.preserve_alpha,
            },
            "output": {
                "prefix": config.output.prefix,
                "suffix": config.output.suffix,
                "include_dimensions": config.output.include_dimensions,
                "format": config.output.format,
                "jpeg_quality": config.output.jpeg_quality,
                "overwrite": config.output.overwrite,
                "increment_digits": config.output.increment_digits,
            },
            "models": {
                "models_dir": config.models.models_dir,
                "auto_download": config.models.auto_download,
                "x2_filename": config.models.x2_filename,
                "x2_url": config.models.x2_url,
                "x4_filename": config.models.x4_filename,
                "x4_url": config.models.x4_url,
            },
            "logging": {
                "level": config.logging.level,
                "console_enabled": config.logging.console_enabled,
                "file_enabled": config.logging.file_enabled,
                "log_dir": config.logging.log_dir,
                "log_filename": config.logging.log_filename,
                "max_bytes": config.logging.max_bytes,
                "backup_count": config.logging.backup_count,
            },
        }
        self._write_yaml(data)

    def _read_yaml(self) -> dict[str, Any]:
        try:
            content = self.config_path.read_text(encoding="utf-8")
            parsed = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise ConfigError(
                f"Invalid YAML syntax in '{self.config_path}': {exc}"
            ) from exc
        except OSError as exc:
            raise ConfigError(
                f"Failed to read config file '{self.config_path}': {exc}"
            ) from exc

        if parsed is None:
            return {}
        if not isinstance(parsed, dict):
            raise ConfigError(
                f"Config file '{self.config_path}' must contain a YAML key-value mapping."
            )
        return parsed

    def _write_yaml(self, data: dict[str, Any]) -> None:
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            yaml_body = yaml.safe_dump(
                data,
                sort_keys=False,
                default_flow_style=False,
                allow_unicode=True,
            )
            full_text = f"{CONFIG_HEADER_COMMENT}\n{yaml_body}"
            self.config_path.write_text(full_text, encoding="utf-8")
        except OSError as exc:
            raise ConfigError(
                f"Failed to write config file '{self.config_path}': {exc}"
            ) from exc

    @classmethod
    def _merge_with_defaults(
        cls,
        defaults: dict[str, Any],
        loaded: dict[str, Any],
        prefix: str = "",
    ) -> tuple[dict[str, Any], list[str]]:
        merged: dict[str, Any] = {}
        added_keys: list[str] = []

        for key, default_value in defaults.items():
            full_key = f"{prefix}.{key}" if prefix else key

            if key not in loaded:
                merged[key] = deepcopy(default_value)
                added_keys.append(full_key)
                continue

            loaded_value = loaded[key]

            if isinstance(default_value, dict):
                if isinstance(loaded_value, dict):
                    sub_merged, sub_added = cls._merge_with_defaults(
                        default_value, loaded_value, prefix=full_key
                    )
                    merged[key] = sub_merged
                    added_keys.extend(sub_added)
                else:
                    merged[key] = deepcopy(default_value)
                    added_keys.append(full_key)
            else:
                merged[key] = loaded_value

        # Preserve any unknown extra keys the user may have added
        for key, value in loaded.items():
            if key not in merged:
                merged[key] = value

        return merged, added_keys

    def _build_app_config(
        self,
        data: dict[str, Any],
        was_created: bool,
        added_keys: list[str],
    ) -> AppConfig:
        dev = data["device"]
        res = data["resize"]
        out = data["output"]
        mod = data["models"]
        log = data["logging"]

        device_mode = str(dev["mode"]).strip().lower()
        if device_mode not in {"auto", "cuda", "cpu"}:
            raise ConfigError(
                f"Invalid device.mode '{dev['mode']}'. Must be 'auto', 'cuda', or 'cpu'."
            )

        tile_size = self._as_int(dev["tile_size"], "device.tile_size", minimum=0)
        tile_pad = self._as_int(dev["tile_pad"], "device.tile_pad", minimum=0)

        downscale_filter = str(res["downscale_filter"]).strip().lower()
        if downscale_filter not in {"lanczos", "bicubic"}:
            raise ConfigError(
                f"Invalid resize.downscale_filter '{res['downscale_filter']}'. "
                "Must be 'lanczos' or 'bicubic'."
            )

        max_dimension = self._as_int(
            res["max_dimension"], "resize.max_dimension", minimum=1
        )
        default_target = (
            str(res["default_target"]).strip()
            if res["default_target"] is not None
            else "4k"
        )

        out_format = str(out["format"]).strip().lower()
        if out_format == "jpeg":
            out_format = "jpg"
        if out_format not in {"same", "png", "jpg", "webp"}:
            raise ConfigError(
                f"Invalid output.format '{out['format']}'. "
                "Must be 'same', 'png', 'jpg', or 'webp'."
            )

        jpeg_quality = self._as_int(
            out["jpeg_quality"], "output.jpeg_quality", minimum=1, maximum=100
        )
        increment_digits = self._as_int(
            out["increment_digits"], "output.increment_digits", minimum=0
        )

        log_level = str(log["level"]).strip().upper()
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ConfigError(
                f"Invalid logging.level '{log['level']}'. "
                "Must be 'DEBUG', 'INFO', 'WARNING', 'ERROR', or 'CRITICAL'."
            )

        max_bytes = self._as_int(log["max_bytes"], "logging.max_bytes", minimum=1024)
        backup_count = self._as_int(
            log["backup_count"], "logging.backup_count", minimum=0
        )

        return AppConfig(
            app_root=self.app_root,
            config_path=self.config_path,
            device=DeviceConfig(
                mode=device_mode,
                use_fp16=bool(dev["use_fp16"]),
                tile_size=tile_size,
                tile_pad=tile_pad,
            ),
            resize=ResizeConfig(
                default_target=default_target,
                max_dimension=max_dimension,
                downscale_filter=downscale_filter,
                preserve_alpha=bool(res["preserve_alpha"]),
            ),
            output=OutputConfig(
                prefix="" if out["prefix"] is None else str(out["prefix"]),
                suffix="" if out["suffix"] is None else str(out["suffix"]),
                include_dimensions=bool(out["include_dimensions"]),
                format=out_format,
                jpeg_quality=jpeg_quality,
                overwrite=bool(out["overwrite"]),
                increment_digits=increment_digits,
            ),
            models=ModelsConfig(
                models_dir=str(mod["models_dir"] or "models").strip(),
                auto_download=bool(mod["auto_download"]),
                x2_filename=str(
                    mod["x2_filename"] or "RealESRGAN_x2plus.pth"
                ).strip(),
                x2_url="" if mod["x2_url"] is None else str(mod["x2_url"]).strip(),
                x4_filename=str(
                    mod["x4_filename"] or "RealESRGAN_x4plus.pth"
                ).strip(),
                x4_url="" if mod["x4_url"] is None else str(mod["x4_url"]).strip(),
            ),
            logging=LoggingConfig(
                level=log_level,
                console_enabled=bool(log["console_enabled"]),
                file_enabled=bool(log["file_enabled"]),
                log_dir="." if log["log_dir"] is None else str(log["log_dir"]).strip(),
                log_filename=str(
                    log["log_filename"] or "img_resizer.log"
                ).strip(),
                max_bytes=max_bytes,
                backup_count=backup_count,
            ),
            was_created=was_created,
            added_keys=added_keys,
        )

    @staticmethod
    def _as_int(
        value: Any,
        field_name: str,
        minimum: int | None = None,
        maximum: int | None = None,
    ) -> int:
        if isinstance(value, bool):
            raise ConfigError(f"Config '{field_name}' must be an integer, got boolean.")
        try:
            num = int(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"Config '{field_name}' must be an integer, got '{value}'."
            ) from exc

        if minimum is not None and num < minimum:
            raise ConfigError(
                f"Config '{field_name}' must be >= {minimum}, got {num}."
            )
        if maximum is not None and num > maximum:
            raise ConfigError(
                f"Config '{field_name}' must be <= {maximum}, got {num}."
            )
        return num
