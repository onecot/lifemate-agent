"""Device selection helpers shared by the model plug-ins."""

from __future__ import annotations

__all__ = ["resolve_device"]


def resolve_device(device: str | None) -> str:
    """Return a concrete torch device.

    ``"auto"`` (or an empty value) selects ``cuda:0`` when CUDA is available,
    otherwise ``cpu``.  Explicit values are returned unchanged so callers can
    still request ``cuda:1``, ``mps``, etc.
    """

    value = (device or "auto").strip()
    if value.lower() not in {"auto", ""}:
        return value
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"
