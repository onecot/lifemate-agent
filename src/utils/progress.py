"""Shared progress bars + logging helpers for the LifeMate scripts.

The repository runs in two very different environments:

* the lightweight ``tanlm/.venv`` used for dry-runs, where ``tqdm`` is **not**
  installed;
* the shared training env, where ``tqdm`` is available.

Every script therefore uses these helpers, which:

* render an interactive ``tqdm`` bar when stderr is a TTY (``mininterval=5``);
* fall back to periodic ``logging`` lines (no ``\\r`` garbage) when the output
  is redirected to a file, so ``tail -f outputs/*.log`` still shows progress,
  ETA and the current metrics.

:func:`log_block` and :func:`log_summary` print the compact header/summary
blocks required by the project conventions.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence

__all__ = [
    "ProgressBar",
    "disable_transformers_progress",
    "quiet_hf_progress",
    "ProgressReporter",
    "format_duration",
    "get_logger",
    "gpu_status",
    "iter_progress",
    "log_block",
    "log_summary",
]

try:  # pragma: no cover - depends on the environment
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None


def get_logger(
    name: str,
    *,
    log_file: str | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Return a logger that writes ``HH:MM:SS level message`` to stderr.

    Calling this twice with the same name does not duplicate handlers.

    Args:
        name: Logger name (usually the script name).
        log_file: Optional path appended to (in addition to the console).
        level: Logging level.
    """

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if not any(getattr(h, "_tanlm_console", False) for h in logger.handlers):
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
        )
        console._tanlm_console = True  # type: ignore[attr-defined]
        logger.addHandler(console)

    if log_file and not any(
        getattr(h, "_tanlm_file", None) == log_file for h in logger.handlers
    ):
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
        )
        file_handler._tanlm_file = log_file  # type: ignore[attr-defined]
        logger.addHandler(file_handler)

    return logger


def quiet_hf_progress(stream: Any = None) -> bool:
    """Silence Hugging Face download bars when the output is not a terminal.

    Must run *before* ``huggingface_hub``/``transformers`` are imported: those
    libraries render ``\r`` progress bars that turn ``nohup`` logs into a mess.

    Returns:
        ``True`` when bars were disabled.
    """

    output = stream if stream is not None else sys.stderr
    if getattr(output, "isatty", lambda: False)():
        return False
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    return True


def disable_transformers_progress() -> None:
    """Disable the ``Loading weights`` bar of transformers (redirected logs)."""

    try:  # pragma: no cover - depends on the transformers version
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
    except Exception:  # pragma: no cover
        pass


def _emit(logger: logging.Logger | None, message: str) -> None:
    if logger is not None:
        logger.info(message)
    else:
        print(message, flush=True)


def format_duration(seconds: float) -> str:
    """Render a duration as ``1h02m03s`` / ``3m05s`` / ``12.4s``."""

    if seconds < 0 or seconds != seconds:  # negative or NaN
        return "?"
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        minutes, rest = divmod(int(seconds), 60)
        return f"{minutes}m{rest:02d}s"
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


def gpu_status(device: str | int | None = None) -> str:
    """Return ``cuda:0 NVIDIA ... 11.8/24.0 GB free`` or ``cpu``.

    Importing torch is optional: the helper degrades to ``cpu`` when torch is
    missing or CUDA is unavailable.
    """

    try:  # pragma: no cover - environment dependent
        import torch
    except ImportError:  # pragma: no cover
        return "cpu (torch not installed)"

    if not torch.cuda.is_available():
        return "cpu"

    index = 0
    if isinstance(device, str) and ":" in device:
        try:
            index = int(device.rsplit(":", 1)[1])
        except ValueError:
            index = 0
    elif isinstance(device, int):
        index = device

    try:  # pragma: no cover - CUDA dependent
        name = torch.cuda.get_device_name(index)
        free, total = torch.cuda.mem_get_info(index)
        return f"cuda:{index} {name} {free / 2**30:.1f}/{total / 2**30:.1f} GB free"
    except Exception:  # pragma: no cover - driver dependent
        return f"cuda:{index}"


def log_block(
    logger: logging.Logger | None,
    title: str,
    rows: Mapping[str, Any] | Sequence[tuple[str, Any]],
    *,
    width: int = 78,
) -> None:
    """Print a compact ``==== title ====`` header block."""

    items = list(rows.items()) if isinstance(rows, Mapping) else list(rows)
    _emit(logger, "=" * width)
    _emit(logger, title)
    for key, value in items:
        _emit(logger, f"{str(key):<12}: {value}")
    _emit(logger, "=" * width)


def log_summary(
    logger: logging.Logger | None,
    title: str,
    rows: Mapping[str, Any] | Sequence[tuple[str, Any]],
    *,
    width: int = 78,
) -> None:
    """Print the end-of-run summary block (same layout as the header)."""

    items = list(rows.items()) if isinstance(rows, Mapping) else list(rows)
    _emit(logger, "-" * width)
    _emit(logger, title)
    for key, value in items:
        _emit(logger, f"  {str(key):<24}{value}")
    _emit(logger, "-" * width)


class ProgressBar:
    """Progress display for manually driven loops.

    Interactive terminals get a ``tqdm`` bar (``mininterval=5``); redirected
    output gets one ``logging`` line every ``log_every`` updates plus a final
    100 % line, so no carriage returns end up in ``outputs/*.log``.
    """

    def __init__(
        self,
        total: int | None = None,
        *,
        desc: str = "",
        logger: logging.Logger | None = None,
        log_every: int = 0,
        unit: str = "it",
        mininterval: float = 5.0,
        stream: Any = None,
    ) -> None:
        self.total = total
        self.desc = desc
        self.logger = logger
        self.unit = unit
        self.log_every = max(0, int(log_every))
        self.count = 0
        self._postfix = ""
        self._started = time.perf_counter()
        self._last_logged = 0
        self._closed = False

        output = stream if stream is not None else sys.stderr
        self._bar = None
        if _tqdm is not None and getattr(output, "isatty", lambda: False)():
            self._bar = _tqdm(
                total=total,
                desc=desc,
                unit=unit,
                mininterval=mininterval,
                dynamic_ncols=True,
                leave=False,
                file=output,
            )

    # -- driving the bar ------------------------------------------------
    def update(self, increment: int = 1, postfix: str | None = None) -> None:
        """Advance the bar (and optionally replace the metrics suffix)."""

        if self._closed:
            return
        if postfix is not None:
            self._postfix = postfix
        self.count += increment
        if self._bar is not None:
            self._bar.update(increment)
            if self._postfix:
                self._bar.set_postfix_str(self._postfix, refresh=False)
            return

        due = (
            self.log_every > 0
            and self.count - self._last_logged >= self.log_every
        ) or (self.total is not None and self.count >= self.total)
        if due:
            self._last_logged = self.count
            _emit(self.logger, self._status_line())

    def _status_line(self) -> str:
        elapsed = max(time.perf_counter() - self._started, 1e-9)
        speed = self.count / elapsed
        if self.total is None:
            text = f"{self.desc}: {self.count} | {speed:.2f} {self.unit}/s"
        else:
            percent = 100.0 * self.count / max(self.total, 1)
            text = (
                f"{self.desc}: {self.count}/{self.total} "
                f"({percent:5.1f}%) | {speed:.2f} {self.unit}/s"
            )
            remaining = max(self.total - self.count, 0)
            if speed > 0 and remaining:
                text += f" | ETA {format_duration(remaining / speed)}"
        if self._postfix:
            text += f" | {self._postfix}"
        return text

    # -- display helpers ------------------------------------------------
    def set_description(self, description: str) -> None:
        """Change the leading label (tqdm only)."""

        self.desc = description
        if self._bar is not None:
            self._bar.set_description(description)

    def set_postfix_str(self, text: str) -> None:
        """Attach the current metrics to the next refresh/log line."""

        self._postfix = text
        if self._bar is not None:
            self._bar.set_postfix_str(text, refresh=False)

    def close(self) -> None:
        """Close the bar, flushing a final 100 % line when redirected."""

        if self._closed:
            return
        self._closed = True
        if self._bar is not None:
            self._bar.close()
            return
        if self.count and self.count != self._last_logged:
            self._last_logged = self.count
            _emit(self.logger, self._status_line())


class ProgressReporter:
    """Iterate an iterable while reporting progress.

    Thin wrapper around :class:`ProgressBar` for the common ``for item in ...``
    case.  The bar is always closed, even when the loop breaks early.
    """

    def __init__(
        self,
        iterable: Iterable[Any],
        *,
        total: int | None = None,
        desc: str = "",
        logger: logging.Logger | None = None,
        log_every: int = 50,
        unit: str = "it",
        mininterval: float = 5.0,
        stream: Any = None,
    ) -> None:
        self._iterable = iterable
        self.bar = ProgressBar(
            total if total is not None else _safe_len(iterable),
            desc=desc,
            logger=logger,
            log_every=log_every,
            unit=unit,
            mininterval=mininterval,
            stream=stream,
        )

    @property
    def total(self) -> int | None:
        return self.bar.total

    @property
    def count(self) -> int:
        return self.bar.count

    def __iter__(self) -> Iterator[Any]:
        try:
            for item in self._iterable:
                yield item
                self.bar.update(1)
        finally:
            self.bar.close()

    def set_description(self, description: str) -> None:
        self.bar.set_description(description)

    def set_postfix_str(self, text: str) -> None:
        self.bar.set_postfix_str(text)

    def update(self, increment: int = 1) -> None:
        self.bar.update(increment)

    def close(self) -> None:
        self.bar.close()


def _safe_len(iterable: Iterable[Any]) -> int | None:
    try:
        return len(iterable)  # type: ignore[arg-type]
    except TypeError:
        return None


def iter_progress(iterable: Iterable[Any], **kwargs: Any) -> ProgressReporter:
    """Shortcut for ``ProgressReporter(iterable, **kwargs)``."""

    return ProgressReporter(iterable, **kwargs)
