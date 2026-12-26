"""Unit tests for Source/Target display contrast helpers."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from pyre.image_contrast import (
    ContrastedImagePermutationHelper,
    apply_contrast_array,
    auto_contrast,
    auto_gamma,
    contrast_for_loaded_pair,
    contrast_for_space,
    contrast_key,
    contrasted_permutation_helper,
    image_file_is_crushed,
    is_identity_contrast,
    normalize_contrast,
    read_image_file_stamp,
    reset_contrast_for_space,
    set_contrast_for_space,
)
from pyre.settings.app import AppSettings, ImageDisplayContrast, SavedImageContrast
from pyre.space import Space


class TestNormalizeContrast(unittest.TestCase):
    def test_identity_defaults(self) -> None:
        c = normalize_contrast(ImageDisplayContrast())
        self.assertTrue(is_identity_contrast(c))
        self.assertEqual(c.min, 0.0)
        self.assertEqual(c.max, 255.0)
        self.assertEqual(c.gamma, 1.0)

    def test_clamp_levels_and_gamma(self) -> None:
        c = normalize_contrast(ImageDisplayContrast(min=-10, max=400, gamma=100))
        self.assertEqual(c.min, 0.0)
        self.assertEqual(c.max, 255.0)
        self.assertEqual(c.gamma, 10.0)
        c2 = normalize_contrast(ImageDisplayContrast(min=10, max=200, gamma=0.001))
        self.assertEqual(c2.gamma, 0.01)

    def test_nudge_when_min_ge_max_prefer_max(self) -> None:
        c = normalize_contrast(ImageDisplayContrast(min=100, max=100), prefer_max=True)
        self.assertLess(c.min, c.max)
        self.assertAlmostEqual(c.max, 100.0)

    def test_nudge_when_min_ge_max_prefer_min(self) -> None:
        c = normalize_contrast(ImageDisplayContrast(min=100, max=50), prefer_max=False)
        self.assertLess(c.min, c.max)
        self.assertAlmostEqual(c.min, 100.0)


class TestApplyContrastArray(unittest.TestCase):
    def test_identity_returns_same_object(self) -> None:
        image = np.arange(16, dtype=np.float32).reshape(4, 4)
        out = apply_contrast_array(image, ImageDisplayContrast())
        self.assertIs(out, image)

    def test_identity_copy_when_requested(self) -> None:
        image = np.arange(16, dtype=np.float32).reshape(4, 4)
        out = apply_contrast_array(image, ImageDisplayContrast(), copy_on_identity=True)
        self.assertIsNot(out, image)
        np.testing.assert_array_equal(out, image)

    def test_min_max_stretch(self) -> None:
        image = np.array([[0.0, 127.5, 255.0]], dtype=np.float32)
        out = apply_contrast_array(
            image, ImageDisplayContrast(min=0.0, max=255.0, gamma=1.0))
        np.testing.assert_allclose(out, image, rtol=1e-5)

        stretched = apply_contrast_array(
            image, ImageDisplayContrast(min=0.0, max=127.5, gamma=1.0))
        self.assertAlmostEqual(float(stretched[0, 0]), 0.0, places=4)
        self.assertAlmostEqual(float(stretched[0, 1]), 255.0, places=3)
        self.assertAlmostEqual(float(stretched[0, 2]), 255.0, places=3)

    def test_unit_interval_uses_display_levels_and_keeps_01_range(self) -> None:
        """0–1 mosaics must not be zeroed by 0–255 contrast windows."""
        image = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        out = apply_contrast_array(
            image, ImageDisplayContrast(min=60.4, max=204.0, gamma=1.0))
        self.assertGreater(float(out.max()), 0.1)
        self.assertLessEqual(float(out.max()), 1.0 + 1e-5)
        self.assertAlmostEqual(float(out[0, 0]), 0.0, places=4)
        expected_mid = (0.5 * 255.0 - 60.4) / (204.0 - 60.4)
        self.assertAlmostEqual(float(out[0, 1]), expected_mid, places=3)

    def test_histogram_spreads_unit_interval_into_display_bins(self) -> None:
        from pyre.image_contrast import approximate_image_histogram

        rng = np.random.default_rng(0)
        image = rng.random((64, 64), dtype=np.float32)
        hist = approximate_image_histogram(image)
        self.assertIsNotNone(hist)
        assert hist is not None
        self.assertGreater(hist.NumSamples, 0)
        occupied = sum(1 for count in hist.Bins if count > 0)
        self.assertGreater(occupied, 5)

    def test_gamma_mid_gray(self) -> None:
        # After normalize to [0,1], mid gray 0.5 with gamma=2 → pow(0.5, 0.5) ≈ 0.707 → ~180.3
        image = np.array([[127.5]], dtype=np.float32)
        out = apply_contrast_array(
            image, ImageDisplayContrast(min=0.0, max=255.0, gamma=2.0))
        self.assertAlmostEqual(float(out[0, 0]), 255.0 * (0.5 ** 0.5), places=2)


class TestSettingsContrastHelpers(unittest.TestCase):
    def test_set_and_reset(self) -> None:
        settings = AppSettings()
        written = set_contrast_for_space(
            Space.Source,
            ImageDisplayContrast(min=20, max=200, gamma=1.5),
            settings,
        )
        self.assertEqual(settings.ui.source_contrast.min, written.min)
        reset = reset_contrast_for_space(Space.Source, settings)
        self.assertTrue(is_identity_contrast(reset))
        self.assertTrue(is_identity_contrast(settings.ui.source_contrast))


class TestContrastedPermutationHelper(unittest.TestCase):
    def test_identity_returns_same_helper(self) -> None:
        helper = MagicMock()
        helper.ImageWithMaskAsNoise = np.ones((2, 2), dtype=np.float32)
        out = contrasted_permutation_helper(helper, ImageDisplayContrast())
        self.assertIs(out, helper)

    def test_non_identity_returns_contrasted_copy(self) -> None:
        helper = MagicMock()
        raw = np.full((4, 4), 64.0, dtype=np.float32)
        helper.ImageWithMaskAsNoise = raw
        helper.Image = raw
        helper.Mask = None
        helper.BlendedMask = np.ones((4, 4), dtype=bool)
        helper.Stats = object()
        helper.shape = (4, 4)

        wrapped = contrasted_permutation_helper(
            helper, ImageDisplayContrast(min=0.0, max=128.0, gamma=1.0))
        self.assertIsInstance(wrapped, ContrastedImagePermutationHelper)
        contrasted = wrapped.ImageWithMaskAsNoise  # type: ignore[union-attr]
        self.assertIsNot(contrasted, raw)
        self.assertAlmostEqual(float(contrasted[0, 0]), 127.5, places=1)


class TestCrushedImageAutoContrast(unittest.TestCase):
    """Each image keeps its own contrast; a new one starts at Auto when noise-crushed (Quantized), else the identity."""

    def setUp(self) -> None:
        self._dir = tempfile.mkdtemp(prefix='pyre_crush_contrast_')
        rng = np.random.default_rng(0)
        # Crushed codes as in RC1_Crush Quantized ds32 images: 0-60, median ~29.
        self.codes = np.clip(rng.normal(29, 4, (64, 64)), 0, 60).astype(np.uint8)
        self.crushed_path = os.path.join(self._dir, 'crushed.png')
        info = PngInfo()
        info.add_text('nornir_crush', '{"bits": 8, "step": 412, "version": 1}')
        Image.fromarray(self.codes).save(self.crushed_path, pnginfo=info)
        self.plain_path = os.path.join(self._dir, 'plain.png')
        Image.fromarray(self.codes).save(self.plain_path)

    def tearDown(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def test_detects_crush_chunk(self) -> None:
        self.assertTrue(image_file_is_crushed(self.crushed_path))
        self.assertFalse(image_file_is_crushed(self.plain_path))
        self.assertFalse(image_file_is_crushed(os.path.join(self._dir, 'missing.png')))
        self.assertFalse(image_file_is_crushed(None))

    def test_auto_contrast_spans_the_codes_and_locks_gamma(self) -> None:
        contrast = auto_contrast(self.codes)
        assert contrast is not None
        self.assertGreaterEqual(contrast.min, float(self.codes.min()))
        self.assertLessEqual(contrast.max, float(self.codes.max()) + 1)
        self.assertLess(contrast.max - contrast.min, 60.0)
        self.assertTrue(contrast.auto_gamma)
        # The median code shows at mid grey, to within one code of the ~25-code window (histogram is sampled).
        median = float(np.median(self.codes))
        t = (median - contrast.min) / (contrast.max - contrast.min)
        self.assertAlmostEqual(t ** (1.0 / contrast.gamma), 0.5, delta=0.1)

    def _result(self, path: str) -> MagicMock:
        r = MagicMock()
        r.image_fullpath = path
        r.permutations.Image = self.codes
        return r

    def _load(self, settings: AppSettings, source: str, target: str) -> None:
        from pyre.settings.app import ImageAndMaskPath

        settings.stos.source_image = ImageAndMaskPath(image_fullpath=source, mask_fullpath=None)
        settings.stos.target_image = ImageAndMaskPath(image_fullpath=target, mask_fullpath=None)
        load_result = MagicMock()
        load_result.source = self._result(source)
        load_result.target = self._result(target)
        contrast_for_loaded_pair(load_result, settings)

    def test_load_gives_crushed_images_auto_and_others_the_identity(self) -> None:
        """A new image never shows the previous pair's contrast (RC3 1025 showed 0325's, 2026-11-20)."""
        settings = AppSettings()
        settings.ui.target_contrast = ImageDisplayContrast(min=10.0, max=200.0, gamma=1.0)

        self._load(settings, self.crushed_path, self.plain_path)

        self.assertEqual(settings.ui.source_contrast, auto_contrast(self.codes))
        self.assertFalse(is_identity_contrast(settings.ui.source_contrast))
        self.assertTrue(is_identity_contrast(settings.ui.target_contrast))

    def test_a_stos_opened_at_startup_gets_the_same_contrast(self) -> None:
        """A pyre:// link, a command line and the previous session load here; q002374's images were nearly black."""
        import pyre.state
        from unittest import mock

        settings = AppSettings()
        settings.stos.stos_filename = os.path.join(self._dir, 'pair.stos')
        loader = MagicMock()
        for result, path in ((loader.load_stos.return_value.source, self.crushed_path),
                             (loader.load_stos.return_value.target, self.plain_path)):
            result.image_fullpath = path
            result.mask_fullpath = None
            result.permutations.Image = self.codes
        with mock.patch.object(pyre.state, 'resolve_stos_restore_path', return_value=settings.stos.stos_filename), \
                mock.patch.object(pyre.state, 'apply_stos_transform_to_controller'), \
                mock.patch.object(pyre.state, 'get_current_stos_config', return_value=None):
            pyre.state.InitializeStateFromSettings(MagicMock(), image_loader=loader, settings=settings)

        self.assertEqual(settings.ui.source_contrast, auto_contrast(self.codes))
        self.assertTrue(is_identity_contrast(settings.ui.target_contrast))

    def test_each_image_keeps_its_own_contrast_across_pairs(self) -> None:
        """James, 2026-11-20, "97) Yes": contrast is saved per image."""
        other_path = os.path.join(self._dir, 'other.png')
        Image.fromarray(self.codes).save(other_path)
        settings = AppSettings()
        self._load(settings, self.plain_path, other_path)
        mine = ImageDisplayContrast(min=20.0, max=180.0, gamma=1.2)
        set_contrast_for_space(Space.Source, mine, settings)

        self._load(settings, other_path, self.crushed_path)  # another pair in between
        self.assertTrue(is_identity_contrast(contrast_for_space(Space.Source, settings=settings)))

        self._load(settings, self.crushed_path, self.plain_path)  # the image comes back, in the other space
        self.assertEqual(mine, contrast_for_space(Space.Target, settings=settings))
        self.assertEqual(mine, settings.ui.target_contrast)

    def test_a_crushed_image_keeps_a_contrast_the_user_set(self) -> None:
        settings = AppSettings()
        self._load(settings, self.crushed_path, self.plain_path)
        mine = ImageDisplayContrast(min=5.0, max=50.0, gamma=1.0)
        set_contrast_for_space(Space.Source, mine, settings)
        self._load(settings, self.crushed_path, self.plain_path)
        self.assertEqual(mine, settings.ui.source_contrast)
        saved = settings.ui.image_contrasts[contrast_key(self.crushed_path)]
        self.assertEqual(saved.stamp, read_image_file_stamp(self.crushed_path)[0])
        assert saved.stamp is not None
        self.assertEqual(saved.stamp.crush_step, 412.0)

    def test_a_rewritten_crushed_image_gets_auto_for_its_new_codes(self) -> None:
        """RC3 1506/1619: a reimport rewrote the PNG with another step, and the old min/max no longer fit."""
        settings = AppSettings()
        self._load(settings, self.crushed_path, self.plain_path)
        mine = ImageDisplayContrast(min=5.0, max=50.0, gamma=1.0)
        set_contrast_for_space(Space.Source, mine, settings)
        old_stamp = settings.ui.image_contrasts[contrast_key(self.crushed_path)].stamp

        self.codes = np.clip(self.codes.astype(np.int32) * 3, 0, 255).astype(np.uint8)
        info = PngInfo()
        info.add_text('nornir_crush', '{"bits": 8, "step": 137, "version": 1}')
        Image.fromarray(self.codes).save(self.crushed_path, pnginfo=info)
        st = os.stat(self.crushed_path)
        os.utime(self.crushed_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))

        self._load(settings, self.crushed_path, self.plain_path)
        expected = auto_contrast(self.codes)
        self.assertEqual(expected, settings.ui.source_contrast)
        self.assertNotEqual(mine, settings.ui.source_contrast)
        saved = settings.ui.image_contrasts[contrast_key(self.crushed_path)]
        assert saved.stamp is not None
        self.assertNotEqual(old_stamp, saved.stamp)
        self.assertEqual(saved.stamp.crush_step, 137.0)
        self.assertEqual(normalize_contrast(saved), expected)

    def test_an_entry_without_a_stamp_is_stale(self) -> None:
        """Contrasts saved by older Pyre have no stamp: the image starts again at its default, then is stamped."""
        settings = AppSettings()
        settings.ui.image_contrasts = {
            contrast_key(self.crushed_path): SavedImageContrast(min=5.0, max=50.0, gamma=1.0),
            contrast_key(self.plain_path): SavedImageContrast(min=20.0, max=180.0, gamma=1.2),
        }
        self._load(settings, self.crushed_path, self.plain_path)

        self.assertEqual(auto_contrast(self.codes), settings.ui.source_contrast)
        saved = settings.ui.image_contrasts[contrast_key(self.crushed_path)]
        self.assertEqual(saved.stamp, read_image_file_stamp(self.crushed_path)[0])
        self.assertTrue(is_identity_contrast(settings.ui.target_contrast))
        self.assertNotIn(contrast_key(self.plain_path), settings.ui.image_contrasts)

    def test_settings_round_trip_and_older_pyre_ignores_the_stamp(self) -> None:
        settings = AppSettings()
        self._load(settings, self.crushed_path, self.plain_path)
        text = settings.model_dump_json()
        again = AppSettings.model_validate_json(text)
        self.assertEqual(settings.ui.image_contrasts, again.ui.image_contrasts)
        # Older Pyre reads each entry as a plain ImageDisplayContrast; the extra field is ignored.
        entry_json = again.ui.image_contrasts[contrast_key(self.crushed_path)].model_dump_json()
        old = ImageDisplayContrast.model_validate_json(entry_json)
        self.assertEqual(normalize_contrast(old), settings.ui.source_contrast)

    def test_the_key_ignores_case_and_relative_paths_on_windows(self) -> None:
        cwd = os.getcwd()
        try:
            os.chdir(self._dir)
            self.assertEqual(contrast_key(self.plain_path), contrast_key('plain.png'))
        finally:
            os.chdir(cwd)
        if os.name == 'nt':
            self.assertEqual(contrast_key(self.plain_path), contrast_key(self.plain_path.upper()))


class TestAutoGamma(unittest.TestCase):
    """Viking's Auto gamma: the median pixel between min and max shows at mid grey."""

    @staticmethod
    def _hist(values: np.ndarray):
        from pyre.image_contrast import approximate_image_histogram
        return approximate_image_histogram(values, sample_fraction=1.0)

    def test_median_in_the_dark_quarter_lifts(self) -> None:
        values = np.full((32, 32), 64, dtype=np.uint8)
        gamma = auto_gamma(self._hist(values), 0.0, 255.0)
        self.assertAlmostEqual((64.0 / 255.0) ** (1.0 / gamma), 0.5, delta=0.01)
        self.assertGreater(gamma, 1.0)

    def test_skips_bin_zero_and_pixels_outside_the_window(self) -> None:
        values = np.zeros((40, 40), dtype=np.uint8)
        values[:10] = 200       # inside the window
        values[10:12] = 250     # above the window
        self.assertAlmostEqual(auto_gamma(self._hist(values), 100.0, 240.0),
                               float(np.log((200.0 - 100.0) / 140.0) / np.log(0.5)), places=2)

    def test_limits_and_fallbacks(self) -> None:
        self.assertEqual(auto_gamma(None, 0.0, 255.0), 1.0)
        values = np.full((8, 8), 250, dtype=np.uint8)
        self.assertEqual(auto_gamma(self._hist(values), 0.0, 100.0), 1.0)  # no pixel inside
        self.assertEqual(auto_gamma(self._hist(np.full((8, 8), 1, dtype=np.uint8)), 0.0, 255.0), 4.0)

    def test_normalize_keeps_the_flag(self) -> None:
        c = normalize_contrast(ImageDisplayContrast(min=10, max=5, gamma=2.0, auto_gamma=True))
        self.assertTrue(c.auto_gamma)


class TestAutoContrastIgnoresMaskedPixels(unittest.TestCase):
    """Auto skips bin 0, as auto_gamma and Viking do (RC3 1025, 2026-11-20).

    About 17% of an RC3 section image is masked border at 0, which pinned Auto's min at 0
    and so its gamma at the 0.25 limit.
    """

    def test_min_comes_from_the_tissue_not_the_border(self) -> None:
        rng = np.random.default_rng(1)
        values = rng.integers(135, 188, size=(200, 200)).astype(np.uint8)
        values[:40] = 0
        contrast = auto_contrast(values)
        self.assertIsNotNone(contrast)
        self.assertGreater(contrast.min, 130.0)
        self.assertLess(contrast.max, 190.0)
        self.assertGreater(contrast.gamma, 0.5)

    def test_an_all_zero_image_still_returns_a_setting(self) -> None:
        self.assertIsNotNone(auto_contrast(np.zeros((16, 16), dtype=np.uint8)))


if __name__ == '__main__':
    unittest.main()
