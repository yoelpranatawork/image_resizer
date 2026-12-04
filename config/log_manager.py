# config/log_manager.py

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import sys

from config.config_manager import AppConfig


ROOT_LOGGER_NAME = "imgresizer"

FILE_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
FILE_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
CONSOLE_LOG_FORMAT = "[%(levelname)s] %(message)s"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger nested under the 'imgresizer' root logger."""
    if not name or name == ROOT_LOGGER_NAME:
        return logging.getLogger(ROOT_LOGGER_NAME)
    if name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def setup_logging(config: AppConfig, verbose: bool = False) -> logging.Logger:
    """Configure file and console logging from AppConfig."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.propagate = False

    # Close and clear existing handlers safely (important on Windows file locks)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    configured_level = getattr(logging, config.logging.level, logging.INFO)
    effective_level = logging.DEBUG if verbose else configured_level
    logger.setLevel(effective_level)

    if config.logging.file_enabled:
        log_file_path = config.log_file_path
        log_file_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            filename=log_file_path,
            maxBytes=config.logging.max_bytes,
            backupCount=config.logging.backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(effective_level)
        file_handler.setFormatter(
            logging.Formatter(fmt=FILE_LOG_FORMAT, datefmt=FILE_DATE_FORMAT)
        )
        logger.addHandler(file_handler)

    # In PyInstaller --noconsole mode, sys.stdout is None; skip console safely.
    if config.logging.console_enabled and sys.stdout is not None:
        console_handler = logging.StreamHandler(stream=sys.stdout)
        console_handler.setLevel(effective_level)
        console_handler.setFormatter(logging.Formatter(fmt=CONSOLE_LOG_FORMAT))
        logger.addHandler(console_handler)

    if config.was_created:
        logger.info("Created default config file at: %s", config.config_path)
    elif config.added_keys:
        logger.info(
            "Updated config '%s' with missing default keys: %s",
            config.config_path,
            ", ".join(config.added_keys),
        )

    return logger
