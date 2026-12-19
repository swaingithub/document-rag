"""Tiny stdlib-only telemetry: rotating log file + in-session metrics."""

from __future__ import annotations

import logging
from dataclasses import dataclass

LOG_PATH = "rag_app.log"


def get_logger() -> logging.Logger:
    logger = logging.getLogger("rag_app")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


@dataclass
class Metrics:
    """Per-session counters shown in the sidebar."""

    queries: int = 0
    errors: int = 0
    total_ms: float = 0.0
    last_chunks: int = 0

    def record(self, latency_ms: float, chunks: int, error: bool = False) -> None:
        self.queries += 1
        self.total_ms += latency_ms
        self.last_chunks = chunks
        if error:
            self.errors += 1

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.queries if self.queries else 0.0
