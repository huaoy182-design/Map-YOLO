"""Unit tests for CUDAGraphCache."""

from __future__ import annotations

import unittest

import torch

from map_yolo.cuda_graph_runner import CUDAGraphCache


class _TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.act = torch.nn.SiLU()

    def forward(self, x):
        return (self.act(self.conv(x)), None)


class _AnchorCachedNet(torch.nn.Module):
    """Mimics Ultralytics Detect caching shape-dependent anchors/strides on self."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, kernel_size=1)
        self.shape = None
        self.anchors = None
        self.strides = None

    def forward(self, x):
        y = self.conv(x)
        if self.shape != y.shape:
            self.shape = y.shape
            h, w = y.shape[2], y.shape[3]
            self.anchors = torch.linspace(0.0, 1.0, h * w, device=x.device, dtype=x.dtype).view(1, 1, h, w)
            self.strides = torch.full((1, 1, h, w), float(h + w), device=x.device, dtype=x.dtype)
        return (y + self.anchors * self.strides, None)


class CUDAGraphCacheTests(unittest.TestCase):
    def test_cpu_fallback_matches_eager(self):
        model = _TinyNet().eval()
        cache = CUDAGraphCache(warmup=2)
        x = torch.randn(1, 3, 16, 16)
        with torch.no_grad():
            expected = model(x)[0]
        actual = cache.run(model, x)
        self.assertEqual(cache.size, 0)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_matches_eager_and_no_aliasing(self):
        device = torch.device("cuda:0")
        model = _TinyNet().to(device).eval()
        cache = CUDAGraphCache(warmup=2)

        x1 = torch.randn(1, 3, 32, 32, device=device)
        x2 = torch.randn(1, 3, 32, 32, device=device)
        x3 = torch.randn(1, 3, 32, 64, device=device)

        with torch.no_grad():
            e1 = model(x1)[0]
            e2 = model(x2)[0]
            e3 = model(x3)[0]

        y1 = cache.run(model, x1, clone_output=True)
        y2 = cache.run(model, x2, clone_output=True)
        y3 = cache.run(model, x3, clone_output=True)

        self.assertEqual(cache.size, 2)
        self.assertTrue(torch.allclose(y1, e1, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(y2, e2, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(y3, e3, atol=1e-5, rtol=1e-5))
        # Ensure y1 was not overwritten by y2 replay.
        self.assertFalse(torch.allclose(y1, y2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_fp16_matches_eager(self):
        device = torch.device("cuda:0")
        model = _TinyNet().to(device).half().eval()
        cache = CUDAGraphCache(warmup=2)
        x = torch.randn(1, 3, 32, 32, device=device, dtype=torch.float16)
        with torch.no_grad():
            expected = model(x)[0]
        actual = cache.run(model, x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-3, rtol=1e-3))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_preserves_shape_cached_anchors_across_replays(self):
        device = torch.device("cuda:0")
        model = _AnchorCachedNet().to(device).eval()
        cache = CUDAGraphCache(warmup=2)
        x1 = torch.randn(1, 3, 16, 24, device=device)
        x2 = torch.randn(1, 3, 24, 32, device=device)
        with torch.no_grad():
            e1 = model(x1)[0].clone()
            e2 = model(x2)[0].clone()
        y1 = cache.run(model, x1, clone_output=True)
        y2 = cache.run(model, x2, clone_output=True)
        # Replaying shape1 after shape2 overwrote model.anchors must stay exact.
        y1_again = cache.run(model, x1, clone_output=True)
        self.assertTrue(torch.allclose(y1, e1, atol=1e-6))
        self.assertTrue(torch.allclose(y2, e2, atol=1e-6))
        self.assertTrue(torch.allclose(y1_again, e1, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
