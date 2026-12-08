import unittest
from unittest.mock import patch

import hypercoast


class TestDownloadPaceSfrefl(unittest.TestCase):
    def test_download_multiple_granules_by_region_and_date(self):
        bbox = [-98, 26.5, -82.5, 31.5]
        temporal = ("2024-08-06", "2024-08-07")
        granules = [object(), object()]
        paths = ["first.nc", "second.nc"]
        with (
            patch("hypercoast.common.search_pace", return_value=granules) as search,
            patch("hypercoast.common.download_pace", return_value=paths) as download,
        ):
            result = hypercoast.download_pace_sfrefl(
                bbox=bbox, temporal=temporal, count=2, out_dir="data", threads=2
            )
        self.assertEqual(result, paths)
        search.assert_called_once_with(
            bbox=bbox,
            temporal=temporal,
            count=2,
            short_name="PACE_OCI_L2_SFREFL",
            provider="OB_CLOUD",
        )
        download.assert_called_once_with(
            granules, out_dir="data", provider="OB_CLOUD", threads=2
        )

    def test_filter_by_granule_name_without_aop(self):
        name = "PACE_OCI.20240806T185711.L2.SFREFL.V3_1.nc"
        with (
            patch("hypercoast.common.search_pace", return_value=[object()]) as search,
            patch("hypercoast.common.download_pace", return_value=[name]),
        ):
            self.assertEqual(hypercoast.download_pace_sfrefl(granule_name=name), [name])
        search.assert_called_once_with(
            bbox=None,
            temporal=None,
            count=1,
            short_name="PACE_OCI_L2_SFREFL",
            provider="OB_CLOUD",
            granule_name=name,
        )

    def test_no_results_skip_download(self):
        with (
            patch("hypercoast.common.search_pace", return_value=[]),
            patch("hypercoast.common.download_pace") as download,
        ):
            self.assertEqual(hypercoast.download_pace_sfrefl(), [])
        download.assert_not_called()
