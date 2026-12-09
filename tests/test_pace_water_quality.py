# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Tests for the optional PACE water-quality prediction bridge."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import hypercoast
from hypercoast import pace_water_quality


class TestPACEWaterQualityBridge(TestCase):
    def test_calls_optional_backend(self):
        names = (
            "predict_pace_chla",
            "predict_pace_tss",
            "predict_pace_acdom",
            "predict_pace_water_quality",
        )
        for name in names:
            with self.subTest(name=name):
                fn = Mock(return_value=object())
                backend = SimpleNamespace(**{name: fn})
                with patch.object(
                    pace_water_quality, "import_module", return_value=backend
                ):
                    result = getattr(hypercoast, name)(
                        "scene.nc", model_dir="models", output_dir="out"
                    )
                fn.assert_called_once_with(
                    "scene.nc", model_dir="models", output_dir="out"
                )
                self.assertIs(result, fn.return_value)

    def test_missing_backend(self):
        with patch.object(
            pace_water_quality,
            "import_module",
            side_effect=ModuleNotFoundError(name="coastal_water_quality"),
        ):
            with self.assertRaisesRegex(ImportError, "Coastal Water Quality") as error:
                hypercoast.predict_pace_water_quality("scene.nc")
        self.assertIn('python -m pip install "git+', str(error.exception))
        self.assertIn(
            "git+https://github.com/bingqing-liu/Coastal-Water-Quality.git",
            str(error.exception),
        )

    def test_older_backend(self):
        with patch.object(
            pace_water_quality, "import_module", return_value=SimpleNamespace()
        ):
            with self.assertRaisesRegex(ImportError, "predict_pace_tss") as error:
                hypercoast.predict_pace_tss("scene.nc")
        self.assertIn("python -m pip install --upgrade", str(error.exception))
        self.assertIn("restart Python or the notebook kernel", str(error.exception))

    def test_inner_import_error_is_not_hidden(self):
        with patch.object(
            pace_water_quality,
            "import_module",
            side_effect=ModuleNotFoundError(name="torch"),
        ):
            with self.assertRaises(ModuleNotFoundError) as context:
                hypercoast.predict_pace_acdom("scene.nc")
        self.assertEqual(context.exception.name, "torch")
