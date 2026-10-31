"""Tests for the shared progress/logging helpers."""

from __future__ import annotations

import io
import logging
import os
import sys
import unittest
from pathlib import Path

TANLM = Path(__file__).resolve().parents[1]
if str(TANLM) not in sys.path:
    sys.path.insert(0, str(TANLM))

try:
    import tqdm  # noqa: F401

    HAVE_TQDM = True
except ImportError:  # pragma: no cover - lightweight venv
    HAVE_TQDM = False

from src.utils.progress import (  # noqa: E402
    ProgressBar,
    ProgressReporter,
    format_duration,
    gpu_status,
    log_block,
    log_summary,
    quiet_hf_progress,
)


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.stream = io.StringIO()

    def emit(self, record: logging.LogRecord) -> None:
        self.stream.write(record.getMessage() + "\n")


def _logger_with_capture() -> tuple[logging.Logger, _Capture]:
    logger = logging.getLogger("tests.progress")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    capture = _Capture()
    logger.addHandler(capture)
    return logger, capture


class TestProgressBar(unittest.TestCase):
    def test_redirected_logs_periodically_without_carriage_returns(self) -> None:
        logger, capture = _logger_with_capture()
        bar = ProgressBar(
            total=5,
            desc="step",
            logger=logger,
            log_every=2,
            stream=io.StringIO(),  # not a TTY
        )
        for _ in range(5):
            bar.update(1, postfix="loss 1.0")
        bar.close()

        text = capture.stream.getvalue()
        self.assertNotIn("\r", text)
        lines = [line for line in text.splitlines() if line]
        # 2/5, 4/5 and the final 5/5 line.
        self.assertEqual(len(lines), 3)
        self.assertIn("5/5", lines[-1])
        self.assertIn("100.0%", lines[-1])
        self.assertIn("loss 1.0", lines[-1])

    def test_reporter_iterates_and_counts(self) -> None:
        logger, capture = _logger_with_capture()
        seen = list(
            ProgressReporter(
                [1, 2, 3],
                total=3,
                desc="items",
                logger=logger,
                log_every=3,
                stream=io.StringIO(),
            )
        )
        self.assertEqual(seen, [1, 2, 3])
        self.assertIn("3/3", capture.stream.getvalue())

    def test_update_after_close_is_ignored(self) -> None:
        logger, _ = _logger_with_capture()
        bar = ProgressBar(total=2, desc="x", logger=logger, log_every=1, stream=io.StringIO())
        bar.update(1)
        bar.close()
        bar.update(1)
        self.assertEqual(bar.count, 1)


class _TtyBuffer(io.StringIO):
    def isatty(self) -> bool:  # noqa: D102 - test double
        return True


class TestTtyMode(unittest.TestCase):
    @unittest.skipUnless(HAVE_TQDM, "tqdm is only installed in the training env")
    def test_tty_renders_tqdm_without_error(self) -> None:
        logger, _ = _logger_with_capture()
        buffer = _TtyBuffer()
        bar = ProgressBar(total=2, desc="bar", logger=logger, stream=buffer)
        bar.update(1, postfix="loss 1.0")
        bar.close()
        self.assertEqual(bar.count, 1)
        self.assertIsNotNone(bar._bar)


class TestFormatting(unittest.TestCase):
    def test_format_duration(self) -> None:
        self.assertEqual(format_duration(12.34), "12.3s")
        self.assertEqual(format_duration(65), "1m05s")
        self.assertEqual(format_duration(3723), "1h02m03s")

    def test_blocks_contain_title_and_rows(self) -> None:
        logger, capture = _logger_with_capture()
        log_block(logger, "Header", [("a", 1)])
        log_summary(logger, "Summary", {"b": 2})
        text = capture.stream.getvalue()
        self.assertIn("Header", text)
        self.assertIn("a", text)
        self.assertIn("Summary", text)
        self.assertIn("b", text)

    def test_gpu_status_is_a_string(self) -> None:
        self.assertIsInstance(gpu_status(), str)


class TestHfProgress(unittest.TestCase):
    def test_disabled_when_redirected(self) -> None:
        os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
        self.assertTrue(quiet_hf_progress(stream=io.StringIO()))
        self.assertEqual(os.environ["HF_HUB_DISABLE_PROGRESS_BARS"], "1")
        os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)


if __name__ == "__main__":
    unittest.main()
