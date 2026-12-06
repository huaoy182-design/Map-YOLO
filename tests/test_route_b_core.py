"""CPU-only geometry, selection, and mosaic checks with synthetic detections."""

from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from map_yolo.canvas_packing import pack_windows_canvas, unpack_canvas_detections
from map_yolo.ctcf_fusion import FusionConfig
from map_yolo.multires_sampling import window_iou
from map_yolo.semantic_prior import build_prior, extract_p3_probs, p3_heatmaps, select_cluster_windows
import study_route_b_priors_and_packing as study


def _prepared(shape, imgsz):
    boxed = LetterBox((imgsz, imgsz), auto=True, stride=32)(image=np.zeros((*shape, 3), np.uint8))
    hin, win = boxed.shape[:2]
    return SimpleNamespace(shape=shape, input_shape=(hin, win), tensor=torch.empty(1, 3, hin, win)), boxed


def _raw(prepared, nc=2):
    h, w = prepared.input_shape
    anchors = sum((h // stride) * (w // stride) for stride in (8, 16, 32))
    return torch.zeros(1, 4 + nc, anchors)


class P3PriorTest(unittest.TestCase):
    def test_raw_validation_and_union(self):
        prepared, _ = _prepared((64, 96), 96)
        raw = _raw(prepared)
        self.assertEqual(tuple(raw.shape), (1, 6, 126))  # 96 + 24 + 6
        raw[0, 4:, :] = 1
        raw[0, 4, :96] = 0.125
        raw[0, 5, :96] = 0.25
        probs, geometry = extract_p3_probs(raw, prepared, nc=2)
        self.assertEqual(probs.shape, (2, 8, 12))
        self.assertEqual(geometry.padding, (0, 0, 0, 0))
        union, best = p3_heatmaps(probs, geometry)
        np.testing.assert_array_equal(union, np.full((8, 12), 0.34375))
        np.testing.assert_array_equal(best, np.full((8, 12), 0.25))
        for malformed in (raw[:, :, :-1], raw.transpose(1, 2), raw[:, :-1], raw.expand(2, -1, -1)):
            with self.subTest(shape=malformed.shape), self.assertRaisesRegex(ValueError, "one-to-many"):
                extract_p3_probs(malformed, prepared, nc=2)

    def test_asymmetric_letterbox_crops_exact_pad_and_preserves_geometry(self):
        for shape in ((301, 640), (640, 301)):
            with self.subTest(shape=shape):
                prepared, _ = _prepared(shape, 512)
                h, w = prepared.input_shape
                raw = _raw(prepared, nc=1)
                n_p3 = (h // 8) * (w // 8)
                raw[0, 4, :n_p3] = 0.375
                p3 = raw[0, 4, :n_p3].view(h // 8, w // 8)
                if h < w:
                    p3[[0, -1], :] = 1
                    expected_padding, expected_shape = (7, 8, 0, 0), (241, 512)
                    self.assertEqual((h, w), (256, 512))
                else:
                    p3[:, [0, -1]] = 1
                    expected_padding, expected_shape = (0, 0, 7, 8), (512, 241)
                    self.assertEqual((h, w), (512, 256))
                probs, geometry = extract_p3_probs(raw, prepared)
                self.assertEqual(geometry.padding, expected_padding)
                self.assertEqual(geometry.content_shape, expected_shape)
                self.assertEqual(probs.shape, (1, 30, 64) if h < w else (1, 64, 30))
                np.testing.assert_array_equal(probs, np.full(probs.shape, 0.375))
                top, _, left, _ = geometry.padding
                ch, cw = geometry.content_shape
                orig = torch.tensor([[11.5, 20.25, shape[1] - 2.5, shape[0] - 3.25]])
                scale = torch.tensor([cw / shape[1], ch / shape[0]] * 2)
                offset = torch.tensor([left, top] * 2)
                torch.testing.assert_close(scale_boxes((h, w), orig * scale + offset, shape), orig)

    def test_partial_cells_resample_at_original_grid_centers(self):
        prepared, _ = _prepared((301, 640), 512)
        raw = _raw(prepared, nc=1)
        p3 = raw[0, 4, :32 * 64].view(32, 64)
        p3[:] = torch.arange(32, dtype=torch.float32)[:, None] / 200
        p3[[0, 31], :] = 1  # Padding must not leak into the interpolation.
        probs, geometry = extract_p3_probs(raw, prepared)
        union, best = p3_heatmaps(probs, geometry)
        y = (np.arange(30) + 0.5) * 301 / 30
        unpadded_centers = ((np.arange(1, 31) + 0.5) * 8 - 7) * 301 / 241
        expected = np.interp(y, unpadded_centers, np.arange(1, 31) / 200)
        np.testing.assert_allclose(union[:, 9], expected, atol=8e-5)
        np.testing.assert_allclose(union, best, atol=1e-7)

    def test_prior_endpoints_gamma_and_mask(self):
        p_obj = np.array([[0.005, 0.020], [0.080, 0.20]])
        residual = np.array([[20, 10], [5, 0]])
        soft = np.array([[True, False], [False, False]])
        semantic = np.sqrt(p_obj / p_obj.max())
        np.testing.assert_allclose(build_prior(p_obj), semantic, rtol=2e-7)
        np.testing.assert_allclose(build_prior(residual=residual, alpha_res=1), residual / 20)
        mixed = 0.75 * semantic + 0.25 * residual / 20
        np.testing.assert_allclose(build_prior(p_obj, residual=residual, alpha_res=0.25), mixed, rtol=2e-7)
        mixed[0, 0] /= 2
        np.testing.assert_allclose(build_prior(p_obj, residual=residual, alpha_res=0.25, reliable_mask=soft),
                                   mixed, rtol=2e-7)
        self.assertEqual(build_prior(p_obj, reliable_mask=soft, mask_suppress=1)[0, 0], 0)
        np.testing.assert_array_equal(build_prior(np.zeros((2, 2))), np.zeros((2, 2)))

    def test_suspect_deposit_only_for_small_low_score_boxes(self):
        p_obj = np.zeros((2, 3), np.float32)
        regions = [dict(xyxy=[20, 10, 21, 11], confidence=0.02, ref_side=2),
                   dict(xyxy=[10, 0, 11, 1], confidence=0.2, ref_side=24),
                   dict(xyxy=[10, 10, 11, 11], confidence=0.375, ref_side=4),
                   dict(xyxy=[0, 0, 1, 1], confidence=0.019, ref_side=3)]
        result = build_prior(p_obj, suspect_weight=1, suspect_regions=regions, image_shape=(20, 30))
        np.testing.assert_array_equal(result, [[0, 0, 0], [0, 0, 1]])
        np.testing.assert_array_equal(p_obj, np.zeros((2, 3)))


class ClusterSelectorTest(unittest.TestCase):
    def test_cluster_beats_isolated_peak_and_decay_exhausts_the_map(self):
        scores = np.zeros((14, 22), np.float32)
        scores[1, 1] = 1
        scores[8, 14] = scores[11, 17] = 0.75
        params = dict(limit=4, side=40, suppress_iou=0.35)
        peak = select_cluster_windows(scores, (140, 220), **params, method="peak", cell=10)
        self.assertEqual(peak[0], (0, 0, 40, 40))
        selected = select_cluster_windows(scores, (140, 220), **params, decay_factor=0)
        self.assertEqual(selected, [(140, 80, 180, 120), (0, 0, 40, 40)])
        self.assertEqual(np.count_nonzero(scores), 3)

    def test_decay_changes_the_second_pick_and_suppression_blocks_duplicates(self):
        scores = np.zeros((10, 20), np.float32)
        scores[3, 3] = 1
        scores[3, 16] = 0.125
        params = dict(limit=2, side=40, suppress_iou=1)
        unchanged = select_cluster_windows(scores, (100, 200), **params, decay_factor=1)
        decayed = select_cluster_windows(scores, (100, 200), **params, decay_factor=0.05)
        self.assertGreater(window_iou(*unchanged), 0)
        self.assertNotEqual(*unchanged)
        self.assertEqual(window_iou(*decayed), 0)

    def test_fractional_cell_grid_matches_brute_force(self):
        image_shape = (73, 117)
        h, w = image_shape
        score = (np.arange(6 * 9).reshape(6, 9) % 7).astype(np.float32)
        side, stride, iou = 30, 2, 0.3
        ys = (np.arange(6) + 0.5) * h / 6
        xs = (np.arange(9) + 0.5) * w / 9
        ys0 = [0, 24, 43]
        xs0 = [0, 26, 52, 78, 87]
        remaining = score.copy()
        expected = []
        for _ in range(3):
            options = []
            for y in ys0:
                for x in xs0:
                    box = (x, y, x + side, y + side)
                    if all(window_iou(box, old) <= iou for old in expected):
                        mask = ((ys >= y) & (ys < y + side))[:, None] & ((xs >= x) & (xs < x + side))
                        options.append((remaining[mask].sum(), box, mask))
            mass, best, mask = max(options, key=lambda row: row[0])
            self.assertGreater(mass, 0)
            expected.append(best)
            remaining[mask] *= 0.25
        actual = select_cluster_windows(score, image_shape, limit=3, side=side,
                                        suppress_iou=iou, grid_stride=stride, decay_factor=0.25)
        self.assertEqual(actual, expected)

    def test_no_signal_zero_budget_and_tiny_image(self):
        self.assertEqual(select_cluster_windows(np.zeros((3, 5)), (20, 40), limit=5, side=320), [])
        self.assertEqual(select_cluster_windows(np.ones((3, 5)), (20, 40), limit=0, side=320), [])
        self.assertEqual(select_cluster_windows(np.ones((3, 5)), (20, 40), limit=5, side=320),
                         [(0, 0, 40, 20)])


class CanvasPackingTest(unittest.TestCase):
    windows = [(10, 20, 330, 340), (330, 20, 650, 340), (10, 340, 330, 660), (330, 340, 650, 660)]

    def setUp(self):
        self.image = np.zeros((670, 670, 3), np.uint8)
        for i, (x1, y1, x2, y2) in enumerate(self.windows):
            self.image[y1:y2, x1:x2] = [10 + i, 30 + i, 50 + i]

    def test_all_canvas_shapes_padding_and_gutter_pixels(self):
        for tile, size in ((304, 640), (320, 672), (464, 960)):
            with self.subTest(tile=tile):
                canvas, layout = pack_windows_canvas(self.image, self.windows, tile_px=tile)
                self.assertEqual(canvas.shape, (size, size, 3))
                self.assertTrue((canvas[:, tile:tile + 32] == 114).all())
                self.assertTrue((canvas[tile:tile + 32] == 114).all())
                self.assertEqual(len(layout), 4)
                for i, slot in enumerate(layout):
                    x1, y1, x2, y2 = slot.slot_xyxy
                    self.assertEqual(slot.window_index, i)
                    self.assertEqual(slot.window_xyxy, self.windows[i])
                    self.assertTrue((canvas[y1:y2, x1:x2] == [10 + i, 30 + i, 50 + i]).all())
                boxed = LetterBox((size, size), auto=True, stride=32)(image=canvas)
                np.testing.assert_array_equal(boxed, canvas)
        for k, shape in enumerate(((0, 0), (320, 320), (320, 640), (640, 640))):
            with self.subTest(k=k):
                canvas, layout = pack_windows_canvas(self.image, self.windows[:k])
                self.assertEqual(canvas.shape, (*shape, 3))
                self.assertEqual(len(layout), k)
                self.assertEqual(unpack_canvas_detections(np.empty((0, 6)), layout), [[] for _ in range(k)])
                if k in (1, 2):
                    self.assertTrue((canvas[304:, :] == 114).all())
                if k == 3:
                    self.assertTrue((canvas[336:, 336:] == 114).all())

    def test_native_tiles_copy_original_pixels(self):
        image = np.broadcast_to(np.arange(670).astype(np.uint8), (3, 670, 670)).transpose(1, 2, 0)
        with patch("map_yolo.canvas_packing.cv2.resize", side_effect=AssertionError("Native tiles should copy")):
            canvas, layout = pack_windows_canvas(image, self.windows, tile_px=320)
        for slot in layout:
            left, top, right, bottom = slot.slot_xyxy
            x1, y1, x2, y2 = slot.window_xyxy
            np.testing.assert_array_equal(canvas[top:bottom, left:right], image[y1:y2, x1:x2])

    def test_roundtrip_with_zoom_and_distinct_axis_scales(self):
        _, layout = pack_windows_canvas(self.image, [(0, 5, 320, 165), *self.windows[1:]], tile_px=464)
        packed, originals = [], []
        for i, slot in enumerate(layout):
            left, top, _, _ = slot.slot_xyxy
            x, y, _, _ = slot.window_xyxy
            original = np.array([x + 17.25, y + 19.5, x + 71.75, y + 88.5])
            mapped = (original - [x, y, x, y]) * [slot.scale_x, slot.scale_y, slot.scale_x, slot.scale_y]
            mapped += [left, top, left, top]
            packed.append([*mapped, 0.75, i])
            originals.append(original)
        detections = unpack_canvas_detections(np.asarray(packed)[::-1], layout[::-1])
        for i, (row,) in enumerate(detections):
            np.testing.assert_allclose(row["xyxy"], originals[i], atol=1e-10)
            self.assertEqual(row["class_id"], i)
            self.assertEqual(row["confidence"], 0.75)

    def test_gutter_crossing_padding_and_invalid_boxes(self):
        _, layout = pack_windows_canvas(self.image, self.windows[:3])
        dets = [[225, 20, 344, 50, .9, 0],    # Enters the right slot by 8 px.
                [240, 20, 340, 50, .8, 1],    # Enters the right slot by the tolerated 4 px.
                [240, 70, 332, 90, .7, 2],    # Ends in the gutter and clips to slot 0.
                [305, 20, 330, 50, .6, 3],    # Center in gutter.
                [400, 400, 450, 450, .5, 4],  # Empty fourth slot.
                [20, 50, 20, 70, .4, 5],      # Zero width.
                [20, np.nan, 35, 70, .3, 6],
                [20, 235, 50, 345, .2, 7]]    # Enters the slot below by 9 px.
        local = unpack_canvas_detections(dets, layout)
        self.assertEqual([[r["class_id"] for r in rows] for rows in local], [[1, 2], [], []])
        self.assertEqual(local[0][0]["xyxy"][2], self.windows[0][2])
        stricter = unpack_canvas_detections(dets, layout, gutter_tol_px=0)
        self.assertEqual([r["class_id"] for r in stricter[0]], [2])


class StudyProtocolTest(unittest.TestCase):
    def test_run_routes_the_benchmark_predictions_and_timing(self):
        trial = study.Trial("T10", 512, "p3_sem_cluster", 0.0, "packed_640_fast")
        gt = dict(image_root="synthetic", images=[dict(id=8, file_name="frame.png", height=2, width=3)])
        settings = dict(warmup=0, repeats=1)
        predictions = [dict(xyxy=[0, 0, 1, 1], class_id=0, confidence=.9)]
        scout = [dict(xyxy=[1, 0, 2, 1], class_id=1, confidence=.8)]
        windows = [(0, 0, 3, 2)]
        timing = dict(median_ms=21.0)
        quality = dict(tiny_missed_coverage=dict(rate=1.0))
        benchmark = study.Pipeline.benchmark
        with (patch.object(study, "Pipeline", autospec=True) as pipeline_factory,
              patch.object(study, "Quality", autospec=True) as quality_factory,
              patch.object(study, "imread", return_value=np.zeros((2, 3, 3), np.uint8))):
            pipeline = pipeline_factory.return_value
            pipeline.cfg = settings
            pipeline.fusion = FusionConfig()
            pipeline.device = "mock"
            pipeline.torch = SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda device: "mock GPU"),
                                             version=SimpleNamespace(cuda="mock"), __version__="mock")
            pipeline.benchmark.side_effect = lambda gt, trial: benchmark(pipeline, gt, trial)
            pipeline.predict.return_value = predictions, scout, windows
            pipeline.summarize.return_value = timing
            scorer = quality_factory.return_value
            scorer.score.return_value = quality
            methods, _ = study._run(gt, settings, (trial,))
        scorer.score.assert_called_once_with({8: predictions}, {8: scout}, {8: windows}, route=True)
        self.assertIs(methods[trial.name]["timing"], timing)
        self.assertIs(methods[trial.name]["quality"], quality)

    def test_packed_pipeline_uses_one_forward_and_one_nms_for_four_tiles(self):
        class Detector:
            nc = 2

            def __init__(self, imgsz):
                self.imgsz = imgsz
                self.raw_calls = []

            def prepare(self, image):
                prepared, _ = _prepared(image.shape[:2], self.imgsz)
                return prepared

            def raw(self, prepared):
                self.raw_calls.append(prepared.input_shape)
                return _raw(prepared, nc=self.nc)

        image = np.zeros((640, 640, 3), np.uint8)
        windows = [(x, y, x + 320, y + 320) for y in (0, 320) for x in (0, 320)]
        pipeline = study.Pipeline.__new__(study.Pipeline)
        pipeline.torch = torch
        pipeline.fusion = FusionConfig()
        pipeline.cfg = dict(predict=dict(conf=.001, iou=.7, max_det=1000), base_cap=300, reliable_conf=.375,
                            shrink=.1, crop_side=320, budget=4, gutter_px=32, gutter_tol_px=4,
                            suppress_iou=.35, peak_cell=24, decay_factor=.05, grid_stride=1,
                            gamma=.5, mask_suppress=.5)
        scout, sniper = Detector(512), Detector(672)
        nms_rows = [torch.empty((0, 6)), torch.tensor([[12, 15, 20, 27, .9, 1],
                                                        [364, 367, 372, 379, .8, 1]])]
        with (patch.object(pipeline, "sync"), patch.object(pipeline, "detector", side_effect=[scout, sniper]),
              patch.object(study, "select_cluster_windows", return_value=windows),
              patch("ultralytics.utils.nms.non_max_suppression", side_effect=[[r] for r in nms_rows]) as nms):
            trial = study.Trial("T0_640", 512, "p3_sem_cluster", 0.0, "packed_672_native")
            calls = []
            fused, _, chosen = pipeline.predict(image, trial, defaultdict(float), calls)
        self.assertEqual(chosen, windows)
        self.assertEqual(scout.raw_calls, [(512, 512)])
        self.assertEqual(sniper.raw_calls, [(672, 672)])
        self.assertEqual([call[0] for call in calls], ["scout", "sniper"])
        self.assertEqual(nms.call_count, 2)
        self.assertEqual(nms.call_args.kwargs["max_det"], 4000)
        self.assertEqual([r["xyxy"] for r in fused], [[12, 15, 20, 27], [332, 335, 340, 347]])

    def test_full_selection_freezes_and_replays_all_packed_modes(self):
        winner = study.Trial("T10", 512, "hybrid_cluster", 0.5, "packed_960_zoom")
        expected = (*study.BASELINES, replace(winner, inference="packed_640_fast"),
                    replace(winner, inference="packed_672_native"), winner)
        sequential = replace(winner, inference="sequential_4x640")
        self.assertEqual(study._replay_trials(sequential), (*study.BASELINES, sequential, *expected[2:]))
        methods = {}
        for trial in (*study.BASELINES, *study.ROUTES):
            ap = .6 if trial == winner else .5
            methods[trial.name] = dict(trial=asdict(trial), timing=dict(median_ms=30 if trial == winner else 40),
                                       quality=dict(bands={band: dict(ap50_95=ap) for band in ("tiny", "all")}))
        parameter_gt = dict(images=[None] * 220)
        official_gt = dict(images=[None] * 548)
        settings = dict(weights={}, realtime_budget_median_ms=35.0)
        hash_file = study.sha256
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            frozen = out / "frozen-route-b-step2.json"
            official = out / "official_val.json"
            with (patch.object(study, "OUT", out), patch.object(study, "FROZEN", frozen),
                  patch.object(study, "OFFICIAL", official),
                  patch.object(study, "_selection_settings", return_value=settings),
                  patch.object(study, "_load_gt", side_effect=[parameter_gt, official_gt]) as load_gt,
                  patch.object(study, "_run", side_effect=[(methods, {}), ({}, {})]) as run,
                  patch.object(study, "_write_csv"),
                  patch.object(study, "sha256", side_effect=lambda path: (
                      hash_file(path) if path.is_relative_to(out) else "annotations"))):
                study.selection(SimpleNamespace(param_split="multires_220"))
                parameter_path, count = study.PARAM_SPLITS["multires_220"]
                load_gt.assert_called_once_with(parameter_path, count)
                lock = study.read_json(frozen)
                self.assertEqual(lock["official_trials"], [asdict(t) for t in expected])
                study._write_json(frozen, dict(lock, official_trials=lock["official_trials"][:-1]))
                with self.assertRaisesRegex(ValueError, "Frozen Route B trials"):
                    study.official_val()
                load_gt.assert_called_once_with(parameter_path, count)
                study._write_json(frozen, lock)
                study.official_val()
                load_gt.assert_called_with(study.DATA / "official_val.json", 548)
                run.assert_called_with(official_gt, settings, expected)
                self.assertEqual(study.read_json(official)["official_trials"], [t.name for t in expected])
                study.official_val()
                self.assertEqual(run.call_count, 2)
                self.assertEqual(load_gt.call_count, 2)

    def test_official_requires_a_committed_parameters_lock(self):
        with patch.object(study, "FROZEN") as frozen, patch.object(study, "_load_gt") as load_gt:
            frozen.is_file.return_value = False
            with self.assertRaisesRegex(FileNotFoundError, "multires_220"):
                study.official_val()
            load_gt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
