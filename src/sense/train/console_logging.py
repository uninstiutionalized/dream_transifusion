"""Persist console output without hiding it from an interactive terminal."""

import atexit
import os
import sys
import threading
from pathlib import Path
from typing import TextIO


class _TeeStream:
    def __init__(self, console: TextIO, log_file: TextIO, lock: threading.Lock):
        self.console = console
        self.log_file = log_file
        self.lock = lock

    def write(self, text: str) -> int:
        written = self.console.write(text)
        with self.lock:
            self.log_file.write(text)
        return written

    def flush(self) -> None:
        self.console.flush()
        with self.lock:
            self.log_file.flush()

    def isatty(self) -> bool:
        return self.console.isatty()

    def fileno(self) -> int:
        return self.console.fileno()

    @property
    def encoding(self):
        return self.console.encoding

    @property
    def errors(self):
        return self.console.errors


def enable_console_file_logging(output_dir: str | Path) -> Path:
    """Tee stdout/stderr to a rank-specific file until process shutdown."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    filename = "console.log" if rank == 0 else f"console_rank_{rank}.log"
    log_path = output_dir / filename
    log_file = log_path.open("a", encoding="utf-8", errors="backslashreplace", buffering=1)

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    lock = threading.Lock()
    tee_stdout = _TeeStream(original_stdout, log_file, lock)
    tee_stderr = _TeeStream(original_stderr, log_file, lock)
    sys.stdout = tee_stdout
    sys.stderr = tee_stderr

    def close_log() -> None:
        if sys.stdout is tee_stdout:
            sys.stdout = original_stdout
        if sys.stderr is tee_stderr:
            sys.stderr = original_stderr
        log_file.flush()
        log_file.close()

    atexit.register(close_log)
    return log_path
