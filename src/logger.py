"""Create timestamped, aggregate-only runtime logs."""

import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def get_logger(name: str) -> logging.Logger:
    """Return a logger writing to the corresponding local file and stderr."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    directory = Path(__file__).resolve().parents[1] / "logs"
    directory.mkdir(exist_ok=True)
    formatter = logging.Formatter("%(asctime)s IST | %(levelname)s | %(message)s")
    ist = ZoneInfo("Asia/Kolkata")
    formatter.converter = lambda timestamp: datetime.fromtimestamp(timestamp, ist).timetuple()

    for handler in (logging.FileHandler(directory / f"{name}.log"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
