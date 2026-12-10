# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: MIT
"""Test native PACE water-quality dispatch and verified offline caching."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import hypercoast
from hypercoast import _pace_assets, pace_water_quality


class TestNativePACE(TestCase):
    def test_entry_points_keep_model_and_output_overrides(self):
        names = (
            ("chla", ("chla",)),
            ("tss", ("tss",)),
            ("acdom", ("acdom",)),
            ("water_quality", ("chla", "tss", "acdom")),
        )
        for name, products in names:
            with (
                self.subTest(name=name),
                patch.object(pace_water_quality, "_predict") as fn,
            ):
                public = getattr(hypercoast, f"predict_pace_{name}")
                self.assertIs(
                    public("scene.nc", model_dir="models", output_dir="out"),
                    fn.return_value,
                )
                fn.assert_called_once_with("scene.nc", "models", "out", products)

    def test_default_artifact_is_cached_and_rechecked(self):
        data = b"exact PACE test bytes"
        name = "chl-a/test.pth"
        with (
            TemporaryDirectory() as folder,
            patch.dict("os.environ", {"HYPERCOAST_CACHE_DIR": folder}),
            patch.object(_pace_assets, "_HASHES", {name: sha256(data).hexdigest()}),
            patch.object(
                _pace_assets, "urlopen", side_effect=lambda *a, **k: BytesIO(data)
            ) as request,
        ):
            cache = _pace_assets.get_artifacts()
            target = cache / name
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(_pace_assets.get_artifacts(), cache)
            self.assertEqual(request.call_count, 1)
            target.write_bytes(b"damaged")
            self.assertEqual(_pace_assets.get_artifacts(), cache)
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(request.call_count, 2)

    def test_bad_artifact_is_not_published(self):
        name = "chl-a/test.pth"
        with (
            TemporaryDirectory() as folder,
            patch.dict("os.environ", {"HYPERCOAST_CACHE_DIR": folder}),
            patch.object(
                _pace_assets, "_HASHES", {name: sha256(b"reviewed").hexdigest()}
            ),
            patch.object(
                _pace_assets, "urlopen", return_value=BytesIO(b"not reviewed")
            ),
        ):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                _pace_assets.get_artifacts()
            self.assertFalse((Path(folder) / _pace_assets._VERSION / name).exists())
