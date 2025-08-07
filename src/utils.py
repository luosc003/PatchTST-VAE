import logging
import sys
from pathlib import Path


def setup_logging():
    """Configures the logging for the application."""
    from src.config import LOG_DIR

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file_path = LOG_DIR / "runtime.log"

    logger = logging.getLogger()
    if logger.hasHandlers():
        logger.handlers.clear()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] [%(name)s:%(lineno)d] - %(message)s",
        handlers=[
            logging.FileHandler(log_file_path, mode="w"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    logging.info("Logging configured. Log will be saved to %s", log_file_path)
    return logger
