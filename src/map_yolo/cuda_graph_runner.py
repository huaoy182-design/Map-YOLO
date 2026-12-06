"""Static-shape CUDA Graph runner for eliminating Eager PyTorch kernel-launch overhead."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch


def _extract_primary(out):
    return out[0] if isinstance(out, (tuple, list)) else out


def _snapshot_cached_tensors(model: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    """Keep references to shape-cached buffers (e.g. Ultralytics Detect anchors/strides) alive."""
    saved: list[torch.Tensor] = []
    seen: set[int] = set()
    for mod in model.modules():
        for attr in ("anchors", "strides"):
            val = getattr(mod, attr, None)
            if isinstance(val, torch.Tensor) and val.is_cuda and id(val) not in seen:
                seen.add(id(val))
                saved.append(val)
    return tuple(saved)


@dataclass
class _GraphEntry:
    static_input: torch.Tensor
    static_output: torch.Tensor
    graph: torch.cuda.CUDAGraph
    capture_ms: float
    keep_alive: tuple[torch.Tensor, ...] = ()


class CUDAGraphCache:
    """Caches captured CUDA Graphs keyed by (model_id, shape, dtype, device)."""

    def __init__(self, *, warmup: int = 3):
        if warmup < 1:
            raise ValueError("warmup must be >= 1")
        self.warmup = int(warmup)
        self._entries: dict[tuple[int, tuple[int, ...], torch.dtype, str], _GraphEntry] = {}

    @property
    def size(self) -> int:
        return len(self._entries)

    def keys(self) -> list[tuple[int, tuple[int, ...], str, str]]:
        return [(mid, shape, str(dtype), dev) for mid, shape, dtype, dev in self._entries]

    def total_capture_ms(self) -> float:
        return sum(entry.capture_ms for entry in self._entries.values())

    def capture(self, model: torch.nn.Module, shape: tuple[int, ...], dtype: torch.dtype,
                device: torch.device | str) -> _GraphEntry:
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("CUDAGraphCache requires a CUDA device")
        key = (id(model), tuple(int(d) for d in shape), dtype, str(dev))
        if key in self._entries:
            return self._entries[key]

        t0 = perf_counter()
        static_input = torch.empty(key[1], device=dev, dtype=dtype)
        static_input.zero_()

        # Warm up on a dedicated side stream before graph capture (PyTorch best practice).
        side_stream = torch.cuda.Stream(device=dev)
        side_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side_stream), torch.no_grad():
            for _ in range(self.warmup):
                _ = _extract_primary(model(static_input))
        torch.cuda.current_stream(dev).wait_stream(side_stream)
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            static_output = _extract_primary(model(static_input))
        torch.cuda.synchronize(dev)

        entry = _GraphEntry(
            static_input=static_input,
            static_output=static_output,
            graph=graph,
            capture_ms=(perf_counter() - t0) * 1000.0,
            keep_alive=_snapshot_cached_tensors(model),
        )
        self._entries[key] = entry
        return entry

    def run(self, model: torch.nn.Module, tensor: torch.Tensor, *, clone_output: bool = True) -> torch.Tensor:
        if tensor.device.type != "cuda":
            with torch.no_grad():
                return _extract_primary(model(tensor))
        key = (id(model), tuple(int(d) for d in tensor.shape), tensor.dtype, str(tensor.device))
        entry = self._entries.get(key)
        if entry is None:
            entry = self.capture(model, tuple(tensor.shape), tensor.dtype, tensor.device)
        entry.static_input.copy_(tensor)
        entry.graph.replay()
        return entry.static_output.clone() if clone_output else entry.static_output

    def clear(self) -> None:
        self._entries.clear()
