"""Offline matting contract at radius 2; all model/network paths are blocked."""
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw
import edge_matting as matting
import edge_preserve as recovery
import image_qc


class MattingTests(unittest.TestCase):
    def setUp(self):
        self.guards = []
        for name in ("urllib.request.urlopen", "subprocess.run", "comfy_executor.queue_prompt",
                     "comfy_executor.provision_image", "image_visual_qc.call_vision_json",
                     "semantic_validation.LocalQwenSemanticProvider.validate_semantic_locks"):
            guard = patch(name, side_effect=AssertionError("No model/transport allowed"))
            self.guards.append(guard.start()); self.addCleanup(guard.stop)
        self.source = Image.new("RGB", (40, 40), "white")
        ImageDraw.Draw(self.source).rectangle((10, 10, 29, 29), fill=(100, 90, 80))
        self.original = Image.new("L", self.source.size)
        ImageDraw.Draw(self.original).rectangle((12, 12, 27, 27), fill=255)
        self.hard = Image.new("L", self.source.size)
        ImageDraw.Draw(self.hard).rectangle((10, 10, 29, 29), fill=255)
        self.config = matting.MattingConfig(radius=2)

    def tearDown(self):
        for guard in self.guards:
            guard.assert_not_called()

    def apply(self, decontaminate=False, **kwargs):
        return matting.matte_edges(self.source, self.original, self.hard,
            background_rgb=(255, 255, 255), config=replace(self.config, decontaminate=decontaminate, **kwargs))

    def test_soft_range_inward_ramp_rgb_and_immutable_inputs(self):
        before = [img.tobytes() for img in (self.source, self.original, self.hard)]
        final, stats, audit = self.apply()
        alpha = final.getchannel("A")
        self.assertEqual(alpha.getextrema(), (0, 255))
        ramp = [alpha.getpixel((x, 20)) for x in range(9, 14)]
        self.assertEqual(ramp, sorted(ramp))
        self.assertTrue(0 < ramp[1] < ramp[2] < 255)
        self.assertEqual(final.convert("RGB").tobytes(), self.source.tobytes())
        self.assertEqual(stats["changed_rgb_pixels"], 0)
        self.assertEqual(audit, [])
        self.assertEqual(before, [img.tobytes() for img in (self.source, self.original, self.hard)])

    def test_band_and_all_secure_pixels_immutable(self):
        self.original.putpixel((12, 20), 250)
        band = recovery.edge_band(self.original, 2)
        final, stats, audit = self.apply(True)
        self.assertEqual(stats["alpha_changed_outside_band"], 0)
        self.assertEqual(stats["secure_alpha_changed_pixels"], 0)
        self.assertEqual(final.getpixel((12, 20)), (*self.source.getpixel((12, 20)), 250))
        original = self.source.convert("RGBA"); original.putalpha(self.original)
        for before, after, in_band, alpha in zip(original.get_flattened_data(), final.get_flattened_data(),
                                                 band.tobytes(), self.original.tobytes()):
            if not in_band or alpha >= self.config.secure_alpha:
                self.assertEqual(before, after)

    def test_decontamination_partial_band_only_and_pixel_audit(self):
        soft, _, _ = self.apply()
        final, stats, audit = self.apply(True)
        self.assertEqual(soft.getchannel("A").tobytes(), final.getchannel("A").tobytes())
        self.assertGreater(len(audit), 0)
        self.assertEqual(stats["changed_rgb_pixels"], len(audit))
        band = recovery.edge_band(self.original, 2)
        for row in audit:
            xy = row["x"], row["y"]
            self.assertEqual(band.getpixel(xy), 255)
            self.assertTrue(0 < row["alpha"] < 255)
            self.assertLess(row["original_alpha"], self.config.secure_alpha)
            self.assertEqual(tuple(row["rgb_before"]), self.source.getpixel(xy))
            self.assertEqual(tuple(row["rgb_after"]), final.getpixel(xy)[:3])
            self.assertLessEqual(max(abs(a - b) for a, b in zip(row["rgb_before"], row["rgb_after"])), 24)
        actual = sum(a[:3] != b[:3] for a, b in zip(soft.get_flattened_data(), final.get_flattened_data()))
        self.assertEqual(actual, len(audit))

    def test_unmix_clamp_and_unstable_cases_skipped(self):
        config = replace(self.config, decontaminate=True)
        for pixel, alpha, reason in (((100, 90, 80), 1, "low_alpha"), ((0, 0, 0), 128, "unstable_gamut"),
                                     ((150, 150, 150), 160, "correction_too_large")):
            result, actual = matting._unmix(pixel, (255, 255, 255), alpha, config)
            self.assertEqual((result, actual), (pixel, reason))
        result, reason = matting._unmix((39, 40, 40), (255, 255, 255), 215, config)
        self.assertEqual(reason, "corrected")
        self.assertTrue(all(type(v) is int and 0 <= v <= 255 for v in result))

    def test_nan_infinity_bool_and_bad_controls_rejected(self):
        for changes in ({"min_unmix_alpha": 0}, {"min_unmix_alpha": float("nan")},
                        {"unmix_strength": float("inf")}, {"unmix_strength": True},
                        {"decontaminate": "yes"}, {"radius": True}, {"radius": 0},
                        {"secure_alpha": 255}, {"max_unmix_channel_delta": -1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                matting.matte_edges(self.source, self.original, self.hard, background_rgb=(255, 255, 255),
                                    config=replace(self.config, **changes))

    def test_bad_sizes_background_recovery_and_source_rejected(self):
        bad = self.hard.copy(); bad.putpixel((0, 0), 255)
        lower = self.hard.copy(); lower.putpixel((20, 20), 0)
        transparent = self.source.convert("RGBA"); transparent.putalpha(0)
        for source, original, hard, bg in ((self.source, self.original, bad, (255, 255, 255)),
            (self.source, self.original, lower, (255, 255, 255)),
            (self.source, Image.new("L", (2, 2)), self.hard, (255, 255, 255)),
            (transparent, self.original, self.hard, (255, 255, 255)),
            (self.source, self.original, self.hard, (0, 0, 0)),
            (self.source, self.original, self.hard, (230, 230, 230))):
            with self.subTest(bg=bg), self.assertRaises(ValueError):
                matting.matte_edges(source, original, hard, background_rgb=bg, config=self.config)

    def test_hole_guard_remains_active_at_radius_two(self):
        source = Image.new("RGB", (32, 32), "white")
        alpha = Image.new("L", source.size)
        for image, fill in ((source, (100, 90, 80)), (alpha, 255)):
            draw = ImageDraw.Draw(image)
            draw.rectangle((8, 8, 24, 24), fill=fill)
            draw.rectangle((11, 11, 21, 21), fill="white" if image is source else 0)
        hard = alpha.copy()
        ImageDraw.Draw(alpha).rectangle((15, 8, 16, 10), fill=0)
        final, stats, _ = matting.matte_edges(source, alpha, hard, background_rgb=(255, 255, 255), config=self.config)
        self.assertGreater(stats["hole_pixels_prevented"], 0)
        self.assertIsNone(recovery.transparent_holes(final.getchannel("A")).getbbox())

    def test_png_roundtrip_technical_qc_reproducibility_and_no_white_admission(self):
        source = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(source).rectangle((80, 80, 430, 430), fill=(100, 90, 80))
        original = Image.new("L", source.size)
        ImageDraw.Draw(original).rectangle((82, 82, 428, 428), fill=255)
        hard = Image.new("L", source.size)
        ImageDraw.Draw(hard).rectangle((80, 80, 430, 430), fill=255)
        with tempfile.TemporaryDirectory() as temp:
            for decontaminate in (False, True):
                config = replace(self.config, decontaminate=decontaminate)
                first, stats, audit = matting.matte_edges(source, original, hard, background_rgb=(255, 255, 255), config=config)
                second, stats2, audit2 = matting.matte_edges(source, original, hard, background_rgb=(255, 255, 255), config=config)
                self.assertEqual((first.tobytes(), stats, audit), (second.tobytes(), stats2, audit2))
                path = Path(temp) / f"{decontaminate}.png"
                first.save(path)
                with Image.open(path) as decoded:
                    self.assertEqual(decoded.tobytes(), first.tobytes())
                self.assertEqual(image_qc.technical_qc(path, "inventory_icon")["status"], "PASS")
                for rgb, rgba in zip(source.get_flattened_data(), first.get_flattened_data()):
                    if rgb == (255, 255, 255):
                        self.assertEqual(rgba, (255, 255, 255, 0))
                self.assertIsNone(recovery.transparent_holes(first.getchannel("A")).getbbox())


if __name__ == "__main__":
    unittest.main()
