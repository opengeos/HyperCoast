# SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Main module."""

import os
import tempfile
from typing import Union

import numpy as np
import xarray as xr

try:
    import ipyleaflet
    import leafmap

    _HAS_LEAFMAP = True
    _LeafmapMapBase = leafmap.Map
except ImportError:
    ipyleaflet = None  # type: ignore[assignment]
    leafmap = None  # type: ignore[assignment]
    _HAS_LEAFMAP = False
    _LeafmapMapBase = object

from ._emit_water_quality_viz import viz_emit_water_quality
from .anymap import AnymapMap, default_map_backend, has_anymap
from .appeears import (
    AppEEARSClient,
    appeears_area_task,
    appeears_download,
    appeears_emit_layers,
    appeears_layers,
    appeears_login,
    appeears_point_task,
    appeears_products,
    appeears_submit_task,
    appeears_wait,
    read_appeears,
)
from .aviris import (
    aviris_to_image,
    extract_aviris,
    get_aviris_asset_url,
    get_aviris_bounds,
    get_aviris_collection_concept_id,
    get_aviris_granule_ur,
    read_aviris,
)
from .catalog import SearchResult, load_search_result
from .cesl import (
    cesl_to_gdf,
    cesl_to_geojson,
    get_cesl_metadata,
    get_cesl_sites,
    get_cesl_spectrum,
    plot_cesl_spectrum,
    search_cesl,
)
from .cloud import open_cloud_dataset, suggest_chunks, to_cog, to_zarr
from .common import (
    download_acolite,
    download_aviris,
    download_ecostress,
    download_emit,
    download_file,
    download_nasa_data,
    download_pace,
    download_pace_sfrefl,
    image_cube,
    nasa_earth_login,
    open_dataset,
    pca,
    run_acolite,
    search_aviris,
    search_datasets,
    search_ecostress,
    search_emit,
    search_nasa_data,
    search_pace,
    search_pace_chla,
    show_field_data,
)
from .desis import desis_to_image, extract_desis, filter_desis, read_desis
from .emit import (
    emit_to_image,
    emit_to_netcdf,
    plot_emit,
    read_emit,
    read_emit_l2w,
    show_emit_l2w_spectrum,
    viz_emit,
)
from .enmap import enmap_to_image, extract_enmap, read_enmap
from .io_backend import (
    array_to_cog_bytes,
    get_io_backend,
    has_terrio,
    is_wasm,
    resolve_backend,
    set_io_backend,
)
from .neon import extract_neon, neon_to_image, read_neon
from .pace import (
    extract_pace,
    filter_pace,
    grid_pace,
    grid_pace_bgc,
    pace_chla_to_image,
    pace_to_image,
    read_pace,
    read_pace_aop,
    read_pace_bgc,
    read_pace_chla,
    view_pace_pixel_locations,
    viz_pace,
    viz_pace_chla,
)
from .prisma import extract_prisma, prisma_to_image, read_prisma
from .registry import (
    SENSOR_REGISTRY,
    SensorHandler,
    download_sensor,
    extract_sensor,
    get_sensor,
    list_sensors,
    qgis_data_types,
    read_sensor,
    register_sensor,
    registry_as_dict,
    search_sensor,
    sensor_to_image,
)
from .spectral import (
    SpectralLibrary,
    continuum_remove,
    derivative_spectrum,
    match_spectra,
    read_spectral_library,
    spectral_angle,
    spectral_information_divergence,
    write_spectral_library,
)
from .summary import (
    DatasetSummary,
    extract_spectra_to_csv,
    subset_dataset,
    summarize_dataset,
)
from .tanager import (
    download_tanager,
    extract_tanager,
    get_tanager_asset_url,
    grid_tanager,
    read_tanager,
    read_tanager_stac,
    search_tanager,
    tanager_footprints,
    tanager_to_image,
)

try:
    from .ui import SpectralWidget
except ImportError as _ui_err:
    _UI_IMPORT_ERROR = _ui_err

    class SpectralWidget:  # type: ignore[no-redef]
        """Placeholder raising an informative ImportError when UI extras are absent."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "SpectralWidget requires desktop Jupyter UI packages "
                "(bqplot, ipyfilechooser, ipyleaflet, ipywidgets). "
                "In WebAssembly/MapLibre maps, use AnymapMap.enable_spectral_click()."
            ) from _UI_IMPORT_ERROR


from .workflows import (
    WORKFLOW_PRESETS,
    WorkflowPreset,
    apply_workflow,
    band_ratio,
    list_workflows,
    normalized_difference,
    spectral_anomaly,
)
from .wyvern import extract_wyvern, filter_wyvern, read_wyvern, wyvern_to_image

__all__ = [
    "AnymapMap",
    "AppEEARSClient",
    "Map",
    "SENSOR_REGISTRY",
    "SearchResult",
    "SensorHandler",
    "SpectralLibrary",
    "SpectralWidget",
    "WORKFLOW_PRESETS",
    "WorkflowPreset",
    "apply_workflow",
    "array_to_cog_bytes",
    "default_map_backend",
    "has_anymap",
    "is_wasm",
    "appeears_area_task",
    "appeears_download",
    "appeears_emit_layers",
    "appeears_layers",
    "appeears_login",
    "appeears_point_task",
    "appeears_products",
    "appeears_submit_task",
    "appeears_wait",
    "aviris_to_image",
    "band_ratio",
    "cesl_to_gdf",
    "cesl_to_geojson",
    "continuum_remove",
    "desis_to_image",
    "derivative_spectrum",
    "download_acolite",
    "download_aviris",
    "download_ecostress",
    "download_emit",
    "download_file",
    "download_nasa_data",
    "download_pace",
    "download_pace_sfrefl",
    "download_sensor",
    "download_tanager",
    "emit_to_image",
    "emit_to_netcdf",
    "enmap_to_image",
    "DatasetSummary",
    "extract_spectra_to_csv",
    "extract_aviris",
    "extract_desis",
    "extract_enmap",
    "extract_neon",
    "extract_pace",
    "extract_prisma",
    "extract_sensor",
    "extract_tanager",
    "extract_wyvern",
    "filter_desis",
    "filter_pace",
    "filter_wyvern",
    "get_aviris_asset_url",
    "get_aviris_bounds",
    "get_aviris_collection_concept_id",
    "get_aviris_granule_ur",
    "get_cesl_metadata",
    "get_cesl_sites",
    "get_cesl_spectrum",
    "get_io_backend",
    "get_sensor",
    "get_tanager_asset_url",
    "grid_pace",
    "grid_pace_bgc",
    "grid_tanager",
    "has_terrio",
    "image_cube",
    "list_sensors",
    "list_workflows",
    "load_search_result",
    "match_spectra",
    "nasa_earth_login",
    "neon_to_image",
    "open_dataset",
    "pace_chla_to_image",
    "pace_to_image",
    "pca",
    "plot_cesl_spectrum",
    "plot_emit",
    "prisma_to_image",
    "qgis_data_types",
    "read_appeears",
    "read_aviris",
    "read_desis",
    "read_emit",
    "read_emit_l2w",
    "read_enmap",
    "read_neon",
    "read_pace",
    "read_pace_aop",
    "read_pace_bgc",
    "read_pace_chla",
    "read_prisma",
    "read_sensor",
    "read_spectral_library",
    "read_tanager",
    "read_tanager_stac",
    "read_wyvern",
    "register_sensor",
    "registry_as_dict",
    "resolve_backend",
    "run_acolite",
    "search_aviris",
    "search_cesl",
    "search_datasets",
    "search_ecostress",
    "search_emit",
    "search_nasa_data",
    "search_pace",
    "search_pace_chla",
    "search_sensor",
    "search_tanager",
    "sensor_to_image",
    "set_io_backend",
    "show_emit_l2w_spectrum",
    "show_field_data",
    "spectral_angle",
    "spectral_anomaly",
    "spectral_information_divergence",
    "tanager_footprints",
    "normalized_difference",
    "open_cloud_dataset",
    "suggest_chunks",
    "subset_dataset",
    "summarize_dataset",
    "tanager_to_image",
    "to_cog",
    "to_zarr",
    "view_pace_pixel_locations",
    "viz_emit",
    "viz_emit_water_quality",
    "viz_pace",
    "viz_pace_chla",
    "wyvern_to_image",
    "write_spectral_library",
]


class Map(_LeafmapMapBase):
    """Interactive map for HyperCoast.

    Uses ``leafmap.Map`` (ipyleaflet) by default on desktop when ``leafmap`` is
    installed, and automatically switches to :class:`~hypercoast.anymap.AnymapMap`
    (``anymap-ts`` + ``cog-tiler-wasm``) in WebAssembly/Pyodide environments,
    when ``leafmap`` is unavailable, or when ``backend="anymap"`` is requested.

    Attributes:
        Any attributes inherited from ``leafmap.Map`` (or ``AnymapMap`` when
        using the ``anymap`` backend).
    """

    def __new__(cls, *args, backend=None, **kwargs):
        """Dispatch to ``AnymapMap`` or ``leafmap.Map`` based on ``backend``."""
        chosen = (
            str(backend).strip().lower()
            if backend is not None
            else default_map_backend()
        )
        if chosen in ("anymap", "wasm", "maplibre"):
            return AnymapMap(*args, **kwargs)
        if chosen != "leafmap":
            raise ValueError(
                f"Invalid map backend {backend!r}. "
                "Expected 'leafmap', 'anymap', 'wasm', or 'maplibre'."
            )
        if not _HAS_LEAFMAP:
            raise ImportError(
                "The 'leafmap' map backend requires leafmap and ipyleaflet. "
                "Install them or use Map(backend='anymap') with anymap-ts."
            )
        return super().__new__(cls)

    def __init__(self, *args, backend=None, **kwargs):
        """Initializes a new instance of the Map class.

        Args:
            *args: Positional arguments forwarded to the parent class.
            backend (str, optional): Map backend (``'leafmap'`` or ``'anymap'`` /
                ``'wasm'`` / ``'maplibre'``). Defaults to ``'anymap'`` in WASM
                or when ``leafmap`` is absent, else ``'leafmap'``.
            **kwargs: Arbitrary keyword arguments passed to the parent class.
        """
        super().__init__(*args, **kwargs)
        self._spectral_data = {}
        self._plot_options = None
        self._plot_marker_cluster = ipyleaflet.MarkerCluster(name="Marker Cluster")

    def add(self, obj, position="topright", xlim=None, ylim=None, **kwargs):
        """Add a layer to the map.

        Args:
            obj (str or object): The name of the layer or a layer object.
            position (str, optional): The position of the layer widget. Can be
                'topright', 'topleft', 'bottomright', or 'bottomleft'. Defaults
                to 'topright'.
            xlim (tuple, optional): The x-axis limits of the plot. Defaults to None.
            ylim (tuple, optional): The y-axis limits of the plot. Defaults to None.
            **kwargs: Arbitrary keyword arguments that are passed to the parent
                class's add_layer method.
        """

        if isinstance(obj, str):
            if obj == "spectral":

                SpectralWidget(self, position=position, xlim=xlim, ylim=ylim, **kwargs)
                self.set_plot_options(add_marker_cluster=True)
            else:
                super().add(obj, **kwargs)

        else:
            super().add(obj, **kwargs)

    def search_emit(self, default_dataset="EMITL2ARFL"):
        """
        Adds a NASA Earth Data search tool to the map with a default dataset for
            EMIT.

        Args:
            default_dataset (str, optional): The default dataset to search for.
                Defaults to "EMITL2ARFL".
        """
        self.add("nasa_earth_data", default_dataset=default_dataset)

    def search_aviris(self, default_dataset="AV3_L2A_RFL_2357"):
        """
        Adds a NASA Earth Data search tool to the map with a default dataset for
            AVIRIS.

        Args:
            default_dataset (str, optional): The default dataset to search for.
                Defaults to "AV3_L2A_RFL_2357".
        """
        self.add("nasa_earth_data", default_dataset=default_dataset)

    def search_pace(self, default_dataset="PACE_OCI_L2_AOP_NRT"):
        """
        Adds a NASA Earth Data search tool to the map with a default dataset for
            PACE.

        Args:
            default_dataset (str, optional): The default dataset to search for.
                Defaults to "PACE_OCI_L2_AOP_NRT".
        """
        self.add("nasa_earth_data", default_dataset=default_dataset)

    def search_ecostress(self, default_dataset="ECO_L2T_LSTE"):
        """
        Adds a NASA Earth Data search tool to the map with a default dataset for
            ECOSTRESS.

        Args:
            default_dataset (str, optional): The default dataset to search for.
                Defaults to "ECO_L2T_LSTE".
        """
        self.add("nasa_earth_data", default_dataset=default_dataset)

    def add_raster(
        self,
        source,
        indexes=None,
        colormap=None,
        vmin=None,
        vmax=None,
        nodata=None,
        attribution=None,
        layer_name="Raster",
        layer_index=None,
        zoom_to_layer=True,
        visible=True,
        opacity=1.0,
        array_args=None,
        client_args={"cors_all": False},
        open_args=None,
        **kwargs,
    ):
        """Add a local raster dataset to the map.
            If you are using this function in JupyterHub on a remote server
                (e.g., Binder, Microsoft Planetary Computer) and
            if the raster does not render properly, try installing
                jupyter-server-proxy using `pip install jupyter-server-proxy`,
            then running the following code before calling this function. For
                more info, see https://bit.ly/3JbmF93.

            import os
            os.environ['LOCALTILESERVER_CLIENT_PREFIX'] = 'proxy/{port}'

        Args:
            source (str): The path to the GeoTIFF file or the URL of the Cloud
                Optimized GeoTIFF.
            indexes (int, optional): The band(s) to use. Band indexing starts
                at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band. See
                https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                Default is greyscale.
            vmin (float, optional): The minimum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            vmax (float, optional): The maximum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            nodata (float, optional): The value from the band to use to interpret
                as not valid data. Defaults to None.
            attribution (str, optional): Attribution for the source raster. This
                defaults to a message about it being a local file.. Defaults to None.
            layer_name (str, optional): The layer name to use. Defaults to 'Raster'.
            layer_index (int, optional): The index of the layer. Defaults to None.
            zoom_to_layer (bool, optional): Whether to zoom to the extent of the
                layer. Defaults to True.
            visible (bool, optional): Whether the layer is visible. Defaults to
                True.
            opacity (float, optional): The opacity of the layer. Defaults to 1.0.
            array_args (dict, optional): Additional arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
            client_args (dict, optional): Additional arguments to pass to
                localtileserver.TileClient. Defaults to { "cors_all": False }.
            open_args (dict, optional): Additional arguments to pass to
                rioxarray.open_rasterio.

        """

        if array_args is None:
            array_args = {}
        if open_args is None:
            open_args = {}

        if nodata is None:
            nodata = np.nan
        super().add_raster(
            source,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            layer_index=layer_index,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            opacity=opacity,
            array_args=array_args,
            client_args=client_args,
            **kwargs,
        )

        if isinstance(source, str):
            if resolve_backend() == "terrio" and has_terrio():
                from terrio.xarray import open_rasterio
            else:
                from rioxarray import open_rasterio
            da = open_rasterio(source, **open_args)
            dims = da.dims
            da = da.transpose(dims[1], dims[2], dims[0])

            xds = da.to_dataset(name="data")
            self.cog_layer_dict[layer_name]["xds"] = xds
            # if self.cog_layer_dict[layer_name].get("hyper") is None:
            #     self.cog_layer_dict[layer_name]["hyper"] = "COG"

        self.cog_layer_dict[layer_name]["type"] = "LOCAL"

    def add_dataset(
        self,
        source,
        indexes=None,
        colormap=None,
        vmin=None,
        vmax=None,
        nodata=None,
        attribution=None,
        layer_name="Raster",
        zoom_to_layer=True,
        visible=True,
        array_args=None,
        open_args=None,
        **kwargs,
    ):
        from .io_backend import export_to_image

        if array_args is None:
            array_args = {}

        if open_args is None:
            open_args = {}

        if isinstance(source, str):
            if resolve_backend() == "terrio" and has_terrio():
                from terrio.xarray import open_rasterio
            else:
                from rioxarray import open_rasterio
            da = open_rasterio(source, **open_args)
            dims = da.dims
            da = da.transpose(dims[1], dims[2], dims[0])
            xds = da.to_dataset(name="data")

        elif not isinstance(source, xr.Dataset):
            raise ValueError(
                "source must be a path to a raster file or an xarray.Dataset object."
            )
        else:
            xds = source

        if indexes is None:
            if xds.sizes[dims[2]] < 3:
                indexes = [1]
            elif xds.sizes[dims[2]] < 4:
                indexes = [1, 2, 3]
            else:
                indexes = [3, 2, 1]

        bands = [i - 1 for i in indexes]
        da = xds.isel(band=bands)["data"]
        image = export_to_image(da, output=None, transpose=False)

        self.add_raster(
            image,
            indexes=None,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            array_args=array_args,
            **kwargs,
        )

        self.cog_layer_dict[layer_name]["xds"] = xds
        self.cog_layer_dict[layer_name]["type"] = "XARRAY"
        self.cog_layer_dict[layer_name]["hyper"] = "XARRAY"
        self.cog_layer_dict[layer_name]["band_names"] = [
            "b" + str(i) for i in xds.coords["band"].values.tolist()
        ]
        self.cog_layer_dict[layer_name]["indexes"] = indexes
        self.cog_layer_dict[layer_name]["vis_bands"] = ["b" + str(i) for i in indexes]

    def add_emit(
        self,
        source,
        wavelengths=None,
        indexes=None,
        colormap=None,
        vmin=None,
        vmax=None,
        nodata=np.nan,
        attribution=None,
        layer_name="EMIT",
        zoom_to_layer=True,
        visible=True,
        array_args=None,
        **kwargs,
    ):
        """Add an EMIT dataset to the map.
            If you are using this function in JupyterHub on a remote server
                (e.g., Binder, Microsoft Planetary Computer) and
            if the raster does not render properly, try installing
                jupyter-server-proxy using `pip install jupyter-server-proxy`,
            then running the following code before calling this function. For
                more info, see https://bit.ly/3JbmF93.

            import os
            os.environ['LOCALTILESERVER_CLIENT_PREFIX'] = 'proxy/{port}'

        Args:
            source (str): The path to the GeoTIFF file or the URL of the Cloud
                Optimized GeoTIFF.
            indexes (int, optional): The band(s) to use. Band indexing starts
                at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band.
                    See https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                    Default is greyscale.
            vmin (float, optional): The minimum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            vmax (float, optional): The maximum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            nodata (float, optional): The value from the band to use to
                interpret as not valid data. Defaults to None.
            attribution (str, optional): Attribution for the source raster. This
                defaults to a message about it being a local file.. Defaults to None.
            layer_name (str, optional): The layer name to use. Defaults to 'EMIT'.
            zoom_to_layer (bool, optional): Whether to zoom to the extent of the
                layer. Defaults to True.
            visible (bool, optional): Whether the layer is visible. Defaults to
                True.
            array_args (dict, optional): Additional arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
        """

        if array_args is None:
            array_args = {}

        xds = None
        if isinstance(source, str):

            xds = read_emit(source)
            source = emit_to_image(xds, wavelengths=wavelengths)
        elif isinstance(source, xr.Dataset):
            xds = source
            source = emit_to_image(xds, wavelengths=wavelengths)

        self.add_raster(
            source,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            array_args=array_args,
            **kwargs,
        )

        self.cog_layer_dict[layer_name]["xds"] = xds
        self.cog_layer_dict[layer_name]["hyper"] = "EMIT"
        self._update_band_names(layer_name, wavelengths)

    def add_emit_l2w(
        self,
        source,
        wavelengths=None,
        colormap="viridis",
        vmin=None,
        vmax=None,
        layer_name="EMIT L2W",
        max_distance_m=130,
        zoom_to_layer=True,
    ):
        """Display one ACOLITE Rrs band; add "spectral" to inspect native spectra.

        Only pixels with positive, finite Rrs near 559 nm (the water mask
        also used for clicks) and at the preview wavelength are drawn.

        Args:
            source: ACOLITE L2W file path or Dataset from read_emit_l2w().
            wavelengths: One preview wavelength in nm (default 559).
            colormap: Matplotlib colormap name.
            vmin: Optional lower Rrs display limit (sr^-1).
            vmax: Optional upper Rrs display limit (sr^-1).
            layer_name: Name used in the layer and spectral menus.
            max_distance_m: Reject clicks too far from the native pixel center.
            zoom_to_layer: Center the map on this scene.
        """
        from ipyleaflet import ImageOverlay

        from ._emit_l2w_viewer import _Scene

        waves = np.atleast_1d(559 if wavelengths is None else wavelengths).astype(float)
        if waves.size != 1 or not 400 <= waves.item() <= 900:
            raise ValueError("Choose one display wavelength between 400 and 900 nm.")
        if not hasattr(self, "cog_layer_dict"):
            self.cog_layer_dict = {}
        if layer_name in self.cog_layer_dict:
            raise ValueError(f"Choose a unique layer name: {layer_name}")
        wave = waves.item()
        scene = (
            _Scene.from_dataset(source, wavelength=wave)
            if isinstance(source, xr.Dataset)
            else _Scene(source, wavelength=wave)
        )
        uri, bounds, _, _ = scene.overlay_data(max_distance_m, colormap, vmin, vmax)
        layer = ImageOverlay(url=uri, bounds=bounds, name=layer_name)
        self.add(layer)
        self.cog_layer_dict[layer_name] = {
            "hyper": "EMIT_L2W",
            "xds": source if isinstance(source, xr.Dataset) else None,
            "source": scene,
            "max_distance_m": max_distance_m,
            "layer": layer,
        }
        if zoom_to_layer:
            self.fit_bounds(bounds)

    def add_msi_l2a(
        self,
        source,
        bounds=None,
        *,
        vmin=0,
        vmax=0.2,
        layer_name="Sentinel-2 MSI",
        zoom_to_layer=True,
        target_resolution=20,
        backend=None,
    ):
        """Map Level-2A RGB and expose calibrated bands to the Spectral tool.

        Use ``add("spectral")`` to sample the Dataset, not the stretched RGB.
        The wavelength axis uses nominal MSI band centers. This method uses
        the Leafmap/ipyleaflet backend and sends an inline PNG overlay, so
        subset large scenes with ``bounds`` to keep the frontend payload small.

        Args:
            source: Extracted Level-2A SAFE or Dataset from ``read_msi_l2a()``
                with the three RGB bands and at least one additional MSI band.
            bounds: WGS84 west, south, east, north bounds. For a SAFE, required
                and used to limit the read; for a Dataset, only sets the view.
            vmin: Lower RGB reflectance display limit.
            vmax: Upper RGB reflectance display limit.
            layer_name: Unique name in the map and Spectral tool.
            zoom_to_layer: Fit the map to the requested bounds or the layer.
            target_resolution: Common SAFE read grid in meters. The reader
                uses nearest-neighbor samples from each band's native grid.
            backend: Optional SAFE reader backend ("terrio" or "legacy").

        Raises:
            ImportError: If the optional ``legacy`` dependencies (``PIL``,
                ``rasterio``, ``rioxarray``) are not installed.
            ValueError: If display limits, bounds, layer name, or Dataset
                bands/georeferencing are invalid.
        """
        import base64
        from io import BytesIO
        from math import isfinite

        from ipyleaflet import ImageOverlay

        try:
            import rioxarray  # noqa: F401
            from PIL import Image
            from rasterio.warp import transform_bounds
        except ImportError as exc:
            raise ImportError(
                "add_msi_l2a() requires the 'legacy' dependencies "
                "(install 'hypercoast[legacy]')."
            ) from exc

        from .msi_l2a import _MSI_L2A_WAVELENGTHS, _msi_l2a_transform, read_msi_l2a
        from .pair_rgb import _S2_RGB, _display_rgba

        if not (isfinite(vmin) and isfinite(vmax) and vmin < vmax):
            raise ValueError("Set finite display limits with vmin less than vmax.")
        if bounds is not None:
            try:
                bounds = tuple(float(v) for v in bounds)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "bounds must be a finite WGS84 west, south, east, north box."
                ) from exc
            if (
                len(bounds) != 4
                or not np.isfinite(bounds).all()
                or not (
                    -180 <= bounds[0] < bounds[2] <= 180
                    and -90 <= bounds[1] < bounds[3] <= 90
                )
            ):
                raise ValueError(
                    "bounds must be a finite WGS84 west, south, east, north box."
                )
        if not hasattr(self, "cog_layer_dict"):
            self.cog_layer_dict = {}
        if layer_name in self.cog_layer_dict:
            raise ValueError(f"Choose a unique layer name: {layer_name}.")
        if isinstance(source, xr.Dataset):
            ds = source
        else:
            if bounds is None:
                raise ValueError("Supply WGS84 bounds when reading a SAFE.")
            ds = read_msi_l2a(
                source,
                bands=tuple(_MSI_L2A_WAVELENGTHS),
                bounds=bounds,
                target_resolution=target_resolution,
                backend=backend,
            )
        bands = tuple(b for b in _MSI_L2A_WAVELENGTHS if b in ds.data_vars)
        if (
            len(bands) < 4
            or not set(_S2_RGB).issubset(bands)
            or any(ds[b].dims != ("y", "x") for b in bands)
            or not {"crs", "transform"}.issubset(ds.attrs)
        ):
            raise ValueError(
                "Use read_msi_l2a() to load georeferenced RGB and additional MSI bands."
            )
        grid_transform = _msi_l2a_transform(ds)
        rgb = ds[list(_S2_RGB)].to_array(dim="band").rio.write_crs(ds.attrs["crs"])
        rgb = rgb.rio.write_transform(grid_transform).rio.write_nodata(np.nan)
        if rgb.rio.crs.to_epsg() != 3857:
            rgb = rgb.rio.reproject("EPSG:3857")
        west, south, east, north = transform_bounds(
            rgb.rio.crs, "EPSG:4326", *rgb.rio.bounds()
        )
        buffer = BytesIO()
        Image.fromarray((_display_rgba(rgb, vmin, vmax) * 255).astype("uint8")).save(
            buffer, format="PNG"
        )
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
            "ascii"
        )
        layer = ImageOverlay(
            url=uri, bounds=((south, west), (north, east)), name=layer_name
        )
        self.add(layer)
        self.cog_layer_dict[layer_name] = {
            "hyper": "MSI_L2A",
            "xds": ds,
            "bands": bands,
            "wavelengths": np.array([_MSI_L2A_WAVELENGTHS[b] for b in bands]),
            "transform": grid_transform,
            "layer": layer,
        }
        if zoom_to_layer:
            if bounds is not None:
                west, south, east, north = bounds
            self.fit_bounds(((south, west), (north, east)))

    def add_msi_l2w(
        self,
        source,
        wavelengths=None,
        colormap="viridis",
        vmin=None,
        vmax=None,
        layer_name="MSI L2W",
        max_distance_m=130,
        zoom_to_layer=True,
    ):
        """Add an ACOLITE Sentinel-2 L2W Rrs layer with native spectral clicks.

        RGB uses L2W Rrs, not L2R surface reflectance. All three displayed bands
        must be finite for an RGB pixel to be drawn and selectable; no other
        band is required. A single band draws positive finite Rrs. Use
        add("spectral") to inspect the native spectrum under each click.

        Args:
            source: Dataset from read_msi_l2w or a path to an ACOLITE L2W file.
            wavelengths: One wavelength in nm (default 560), or three in
                red, green, blue order. The closest native band must be within
                5 nm of each requested wavelength.
            colormap: Colormap for single-band mode.
            vmin: Lower display limit in sr^-1.
            vmax: Upper display limit in sr^-1.
            layer_name: Unique name for the map layer.
            max_distance_m: Maximum distance to a native pixel in meters.
            zoom_to_layer: Whether to zoom to the layer extent.

        Raises:
            ValueError: If a wavelength is invalid or unavailable, RGB bands
                repeat, the layer name is already used, or no pixels can be drawn.
        """
        from ipyleaflet import ImageOverlay

        from ._emit_l2w_viewer import _Scene

        waves = np.atleast_1d(560 if wavelengths is None else wavelengths).astype(float)
        if (
            waves.ndim != 1
            or waves.size not in (1, 3)
            or not np.isfinite(waves).all()
            or not ((400 <= waves) & (waves <= 900)).all()
        ):
            raise ValueError(
                "Choose one wavelength or three RGB wavelengths in 400-900 nm."
            )
        if not hasattr(self, "cog_layer_dict"):
            self.cog_layer_dict = {}
        if layer_name in self.cog_layer_dict:
            raise ValueError(f"Choose a unique layer name: {layer_name}")
        scene = (
            _Scene.from_dataset(source, msi_wavelengths=waves)
            if isinstance(source, xr.Dataset)
            else _Scene(source, msi_wavelengths=waves)
        )
        uri, bounds, _, _ = scene.overlay_data(
            max_distance_m,
            colormap,
            vmin,
            vmax,
            use_background=False,
        )
        layer = ImageOverlay(url=uri, bounds=bounds, name=layer_name)
        self.add(layer)
        self.cog_layer_dict[layer_name] = {
            "hyper": "EMIT_L2W",  # Same ACOLITE L2W spectral click handler.
            "xds": source if isinstance(source, xr.Dataset) else None,
            "source": scene,
            "max_distance_m": max_distance_m,
            "layer": layer,
        }
        if zoom_to_layer:
            self.fit_bounds(bounds)

    def add_pace(
        self,
        source,
        wavelengths=None,
        indexes=None,
        colormap="jet",
        vmin=None,
        vmax=None,
        nodata=np.nan,
        attribution=None,
        layer_name="PACE",
        zoom_to_layer=True,
        visible=True,
        method="nearest",
        gridded=False,
        array_args=None,
        **kwargs,
    ):
        """Add a PACE dataset to the map.
            If you are using this function in JupyterHub on a remote server
                (e.g., Binder, Microsoft Planetary Computer) and
            if the raster does not render properly, try installing
                jupyter-server-proxy using `pip install jupyter-server-proxy`,
            then running the following code before calling this function. For
                more info, see https://bit.ly/3JbmF93.

            import os
            os.environ['LOCALTILESERVER_CLIENT_PREFIX'] = 'proxy/{port}'

        Args:
            source (str): The path to the GeoTIFF file or the URL of the Cloud
                Optimized GeoTIFF.
            indexes (int, optional): The band(s) to use. Band indexing starts
                at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band. See
                    https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                    Default is greyscale.
            vmin (float, optional): The minimum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            vmax (float, optional): The maximum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            nodata (float, optional): The value from the band to use to interpret
                as not valid data. Defaults to None.
            attribution (str, optional): Attribution for the source raster. This
                defaults to a message about it being a local file.. Defaults to None.
            layer_name (str, optional): The layer name to use. Defaults to 'EMIT'.
            zoom_to_layer (bool, optional): Whether to zoom to the extent of the
                layer. Defaults to True.
            visible (bool, optional): Whether the layer is visible. Defaults to True.
            array_args (dict, optional): Additional arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
        """

        if array_args is None:
            array_args = {}

        if isinstance(source, str):

            source = read_pace(source)

        try:
            image = pace_to_image(
                source, wavelengths=wavelengths, method=method, gridded=gridded
            )

            if isinstance(wavelengths, list) and len(wavelengths) > 1:
                colormap = None

            self.add_raster(
                image,
                indexes=indexes,
                colormap=colormap,
                vmin=vmin,
                vmax=vmax,
                nodata=nodata,
                attribution=attribution,
                layer_name=layer_name,
                zoom_to_layer=zoom_to_layer,
                visible=visible,
                array_args=array_args,
                **kwargs,
            )

            self.cog_layer_dict[layer_name]["xds"] = source
            self.cog_layer_dict[layer_name]["hyper"] = "PACE"
            self._update_band_names(layer_name, wavelengths)
        except Exception as e:
            print(e)

    def add_desis(
        self,
        source,
        wavelengths=[900, 650, 525],
        indexes=None,
        colormap="jet",
        vmin=None,
        vmax=None,
        nodata=np.nan,
        attribution=None,
        layer_name="DESIS",
        zoom_to_layer=True,
        visible=True,
        method="nearest",
        array_args=None,
        **kwargs,
    ):
        """Add a DESIS dataset to the map.
            If you are using this function in JupyterHub on a remote server
                (e.g., Binder, Microsoft Planetary Computer) and
            if the raster does not render properly, try installing
                jupyter-server-proxy using `pip install jupyter-server-proxy`,
            then running the following code before calling this function. For
                more info, see https://bit.ly/3JbmF93.

            import os
            os.environ['LOCALTILESERVER_CLIENT_PREFIX'] = 'proxy/{port}'

        Args:
            source (str): The path to the GeoTIFF file or the URL of the Cloud
                Optimized GeoTIFF.
            indexes (int, optional): The band(s) to use. Band indexing starts
                at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band. See
                https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                Default is 'jet'.
            vmin (float, optional): The minimum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            vmax (float, optional): The maximum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            nodata (float, optional): The value from the band to use to interpret
                as not valid data. Defaults to None.
            attribution (str, optional): Attribution for the source raster. This
                defaults to a message about it being a local file.. Defaults to None.
            layer_name (str, optional): The layer name to use. Defaults to 'EMIT'.
            zoom_to_layer (bool, optional): Whether to zoom to the extent of the
                layer. Defaults to True.
            visible (bool, optional): Whether the layer is visible. Defaults to True.
            array_args (dict, optional): Additional arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
        """
        if array_args is None:
            array_args = {}

        if isinstance(source, str):

            source = read_desis(source)

        image = desis_to_image(source, wavelengths=wavelengths, method=method)

        if isinstance(wavelengths, list) and len(wavelengths) > 1:
            colormap = None

        if isinstance(wavelengths, int):
            wavelengths = [wavelengths]

        if indexes is None:
            if isinstance(wavelengths, list) and len(wavelengths) == 1:
                indexes = [1]
            else:
                indexes = [1, 2, 3]

        self.add_raster(
            image,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            array_args=array_args,
            **kwargs,
        )

        self.cog_layer_dict[layer_name]["xds"] = source
        self.cog_layer_dict[layer_name]["hyper"] = "DESIS"
        self._update_band_names(layer_name, wavelengths)

    def add_wyvern(
        self,
        source,
        wavelengths=None,
        indexes=None,
        colormap="jet",
        vmin=None,
        vmax=None,
        nodata=np.nan,
        attribution=None,
        layer_name="WYVERN",
        zoom_to_layer=True,
        visible=True,
        method="nearest",
        wavelength_list=None,
        array_args=None,
        **kwargs,
    ):
        """Add a WYVERN dataset to the map.
            If you are using this function in JupyterHub on a remote server
                (e.g., Binder, Microsoft Planetary Computer) and
            if the raster does not render properly, try installing
                jupyter-server-proxy using `pip install jupyter-server-proxy`,
            then running the following code before calling this function. For
                more info, see https://bit.ly/3JbmF93.

            import os
            os.environ['LOCALTILESERVER_CLIENT_PREFIX'] = 'proxy/{port}'

        Args:
            source (str): The path to the GeoTIFF file or the URL of the Cloud
                Optimized GeoTIFF.
            indexes (int, optional): The band(s) to use. Band indexing starts
                at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band. See
                https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                Default is 'jet'.
            vmin (float, optional): The minimum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            vmax (float, optional): The maximum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            nodata (float, optional): The value from the band to use to interpret
                as not valid data. Defaults to None.
            attribution (str, optional): Attribution for the source raster. This
                defaults to a message about it being a local file.. Defaults to None.
            layer_name (str, optional): The layer name to use. Defaults to 'WYVERN'.
            zoom_to_layer (bool, optional): Whether to zoom to the extent of the
                layer. Defaults to True.
            visible (bool, optional): Whether the layer is visible. Defaults to True.
            method (str, optional): The method to use for data interpolation.
                Defaults to "nearest".
            wavelength_list (list, optional): The list of wavelengths to use. If
                None, the wavelengths will be inferred from the dataset attributes.
                Defaults to None.
            array_args (dict, optional): Additional arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
        """
        if array_args is None:
            array_args = {}

        if isinstance(source, str):

            source = read_wyvern(source, wavelength_list=wavelength_list)

        image = wyvern_to_image(
            source,
            wavelengths=wavelengths,
            method=method,
            nodata=nodata,
            vmin=vmin,
            vmax=vmax,
        )

        if isinstance(wavelengths, list) and len(wavelengths) > 1:
            colormap = None

        if isinstance(wavelengths, int):
            wavelengths = [wavelengths]

        if indexes is None:
            if isinstance(wavelengths, list) and len(wavelengths) == 1:
                indexes = [1]
            else:
                indexes = [1, 2, 3]

        self.add_raster(
            image,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            array_args=array_args,
            **kwargs,
        )

        self.cog_layer_dict[layer_name]["xds"] = source
        self.cog_layer_dict[layer_name]["hyper"] = "WYVERN"
        self._update_band_names(layer_name, wavelengths)

    def add_neon(
        self,
        source,
        wavelengths=None,
        indexes=None,
        colormap=None,
        vmin=0,
        vmax=0.5,
        nodata=np.nan,
        attribution=None,
        layer_name="NEON",
        zoom_to_layer=True,
        visible=True,
        array_args=None,
        method="nearest",
        **kwargs,
    ):
        """Add an NEON AOP dataset to the map.
            If you are using this function in JupyterHub on a remote server
                (e.g., Binder, Microsoft Planetary Computer) and
            if the raster does not render properly, try installing
                jupyter-server-proxy using `pip install jupyter-server-proxy`,
            then running the following code before calling this function. For
                more info, see https://bit.ly/3JbmF93.

            import os
            os.environ['LOCALTILESERVER_CLIENT_PREFIX'] = 'proxy/{port}'

        Args:
            source (str): The path to the NEON AOP HDF5 file.
            indexes (int, optional): The band(s) to use. Band indexing starts
                at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band. See
                    https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                    Default is greyscale.
            vmin (float, optional): The minimum value to use when colormapping
                the palette when plotting a single band. Defaults to 0.
            vmax (float, optional): The maximum value to use when colormapping
                the palette when plotting a single band. Defaults to 0.5.
            nodata (float, optional): The value from the band to use to
                interpret as not valid data. Defaults to np.nan.
            attribution (str, optional): Attribution for the source raster. This
                defaults to a message about it being a local file.. Defaults to None.
            layer_name (str, optional): The layer name to use. Defaults to 'NEON'.
            zoom_to_layer (bool, optional): Whether to zoom to the extent of the
                layer. Defaults to True.
            visible (bool, optional): Whether the layer is visible. Defaults
                to True.
            array_args (dict, optional): Additional arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
            method (str, optional): The method to use for data interpolation.
                Defaults to "nearest".
        """

        if array_args is None:
            array_args = {}
        xds = None
        if isinstance(source, str):

            xds = read_neon(source)
            source = neon_to_image(xds, wavelengths=wavelengths, method=method)
        elif isinstance(source, xr.Dataset):
            xds = source
            source = neon_to_image(xds, wavelengths=wavelengths, method=method)

        self.add_raster(
            source,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            array_args=array_args,
            **kwargs,
        )

        self.cog_layer_dict[layer_name]["xds"] = xds
        self.cog_layer_dict[layer_name]["hyper"] = "NEON"
        self._update_band_names(layer_name, wavelengths)

    def add_aviris(
        self,
        source,
        wavelengths=None,
        indexes=None,
        colormap=None,
        vmin=0,
        vmax=0.5,
        nodata=np.nan,
        attribution=None,
        layer_name="AVIRIS",
        zoom_to_layer=True,
        visible=True,
        array_args=None,
        method="nearest",
        asset="RFL_ORT",
        visual_asset="RFL_ORT_QL",
        prefer_s3=False,
        open_args=None,
        dataset=None,
        use_cmr=True,
        titiler_cmr_endpoint=None,
        **kwargs,
    ):
        """Add an AVIRIS dataset to the map.
            If you are using this function in JupyterHub on a remote server
                (e.g., Binder, Microsoft Planetary Computer) and
            if the raster does not render properly, try installing
                jupyter-server-proxy using `pip install jupyter-server-proxy`,
            then running the following code before calling this function. For
                more info, see https://bit.ly/3JbmF93.

            import os
            os.environ['LOCALTILESERVER_CLIENT_PREFIX'] = 'proxy/{port}'

        Args:
            source (str, dict, or xarray.Dataset): The path or URL to an AVIRIS
                file, a CMR/earthaccess granule, or an xarray Dataset.
            wavelengths (list, optional): Wavelength values to render and use for
                band metadata. Defaults to None.
            indexes (int, optional): The band(s) to use. Band indexing starts
                at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band. See
                    https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                    Default is greyscale.
            vmin (float, optional): The minimum value to use when colormapping
                the palette when plotting a single band. Defaults to 0.
            vmax (float, optional): The maximum value to use when colormapping
                the palette when plotting a single band. Defaults to 0.5.
            nodata (float, optional): The value from the band to use to
                interpret as not valid data. Defaults to np.nan.
            attribution (str, optional): Attribution for the source raster. This
                defaults to a message about it being a local file.. Defaults to None.
            layer_name (str, optional): The layer name to use. Defaults to 'NEON'.
            zoom_to_layer (bool, optional): Whether to zoom to the extent of the
                layer. Defaults to True.
            visible (bool, optional): Whether the layer is visible. Defaults
                to True.
            array_args (dict, optional): Additional arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
            method (str, optional): The method to use for data interpolation.
                Defaults to "nearest".
            asset (str, optional): AVIRIS granule asset used for the spectral
                dataset when ``source`` is a CMR/earthaccess granule. Defaults
                to ``"RFL_ORT"``.
            visual_asset (str, optional): AVIRIS granule COG asset used for the
                map layer. Set to None to render the map from the spectral
                dataset. Defaults to ``"RFL_ORT_QL"``.
            prefer_s3 (bool, optional): Prefer S3 asset links from granules when
                available. Defaults to False.
            open_args (dict, optional): Extra keyword arguments passed to
                ``read_aviris`` for path, URL, and granule inputs.
            dataset (xarray.Dataset, optional): Pre-opened AVIRIS dataset to
                attach for spectral extraction when ``source`` is a CMR or
                earthaccess granule. Defaults to None.
            use_cmr (bool, optional): Use NASA TiTiler CMR to stream the
                quicklook COG when ``source`` is a CMR or earthaccess granule.
                Defaults to True.
            titiler_cmr_endpoint (str, optional): TiTiler CMR endpoint. Defaults
                to the leafmap default.
        """
        if array_args is None:
            array_args = {}
        if open_args is None:
            open_args = {}

        xds = dataset
        granule_source = None
        cmr_layer = False
        if not isinstance(source, (str, os.PathLike, xr.Dataset)):
            granule_source = source
            if visual_asset is not None and use_cmr:
                concept_id = get_aviris_collection_concept_id(granule_source)
                granule_ur = get_aviris_granule_ur(granule_source)
                if concept_id is None or granule_ur is None:
                    raise ValueError(
                        "The AVIRIS granule is missing CMR collection or granule IDs."
                    )
                self.add_cmr_layer(
                    concept_id=concept_id,
                    granule_ur=granule_ur,
                    backend="rasterio",
                    bands=visual_asset,
                    bands_regex=visual_asset,
                    name=layer_name,
                    attribution=attribution or "NASA Earthdata",
                    opacity=kwargs.pop("opacity", 1.0),
                    shown=visible,
                    titiler_cmr_endpoint=titiler_cmr_endpoint,
                    zoom_to_layer=zoom_to_layer,
                    **kwargs,
                )
                if zoom_to_layer:
                    bounds = get_aviris_bounds(granule_source)
                    if bounds is not None:
                        lon_span = bounds[2] - bounds[0]
                        lat_span = bounds[3] - bounds[1]
                        max_span = max(lon_span, lat_span)
                        if max_span > 0:
                            self.zoom = int(
                                np.clip(np.floor(np.log2(360.0 / max_span)), 1, 18)
                            )
                        self.center = [
                            (bounds[1] + bounds[3]) / 2,
                            (bounds[0] + bounds[2]) / 2,
                        ]
                        self.fit_bounds(
                            [[bounds[1], bounds[0]], [bounds[3], bounds[2]]]
                        )
                cmr_layer = True
            else:
                source = get_aviris_asset_url(
                    granule_source, asset=asset, prefer_s3=prefer_s3
                )

        if isinstance(source, (str, os.PathLike)):
            source = os.fspath(source)

            if xds is None:
                xds = read_aviris(source, method=method, **open_args)
            if granule_source is not None and visual_asset is not None:
                source = get_aviris_asset_url(
                    granule_source, asset=visual_asset, prefer_s3=prefer_s3
                )
            else:
                source = aviris_to_image(xds, wavelengths=wavelengths, method=method)
        elif isinstance(source, xr.Dataset):
            xds = source
            source = aviris_to_image(xds, wavelengths=wavelengths, method=method)

        if cmr_layer:
            if not hasattr(self, "cog_layer_dict"):
                self.cog_layer_dict = {}
            if layer_name not in self.cog_layer_dict:
                self.cog_layer_dict[layer_name] = {}
        elif (
            isinstance(source, str)
            and source.split("?", 1)[0].lower().endswith((".tif", ".tiff"))
            and source.startswith(("http://", "https://", "s3://"))
        ):
            cog_kwargs = kwargs.copy()
            if indexes is not None:
                cog_kwargs["bidx"] = indexes
            self.add_cog_layer(
                source,
                name=layer_name,
                attribution=attribution or "",
                shown=visible,
                zoom_to_layer=zoom_to_layer,
                **cog_kwargs,
            )
        else:
            self.add_raster(
                source,
                indexes=indexes,
                colormap=colormap,
                vmin=vmin,
                vmax=vmax,
                nodata=nodata,
                attribution=attribution,
                layer_name=layer_name,
                zoom_to_layer=zoom_to_layer,
                visible=visible,
                array_args=array_args,
                **kwargs,
            )

        self.cog_layer_dict[layer_name]["xds"] = xds
        self.cog_layer_dict[layer_name]["hyper"] = "AVIRIS"
        self._update_band_names(layer_name, wavelengths)

    def add_prisma(
        self,
        source,
        wavelengths=None,
        indexes=None,
        colormap=None,
        vmin=0,
        vmax=0.5,
        nodata=np.nan,
        attribution=None,
        layer_name="PRISMA",
        zoom_to_layer=True,
        visible=True,
        array_args=None,
        method="nearest",
        **kwargs,
    ):
        """Add a PRISMA dataset to the map.

        This function reads a PRISMA hyperspectral dataset, optionally selects
        specific wavelengths, converts the data to an image, and adds it as a
        raster layer to the map. The dataset can be provided as a file path or
        as an xarray Dataset.

        Args:
            source (str or xarray.Dataset): The path to the PRISMA file or an
                in-memory xarray Dataset containing PRISMA data.
            wavelengths (list or np.ndarray, optional): Specific wavelengths to
                select from the dataset. If None, all wavelengths are used.
                Defaults to None.
            indexes (int or list, optional): The band(s) to display. Band
                indexing starts at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band. See:
                https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                Default is greyscale.
            vmin (float, optional): The minimum value for color mapping when
                plotting a single band. Defaults to 0.
            vmax (float, optional): The maximum value for color mapping when
                plotting a single band. Defaults to 0.5.
            nodata (float, optional): Value in the raster to interpret as
                no-data. Defaults to np.nan.
            attribution (str, optional): Attribution for the source raster.
                Defaults to None.
            layer_name (str, optional): The name to assign to the map layer.
                Defaults to "PRISMA".
            zoom_to_layer (bool, optional): Whether to zoom the map to the
                extent of the layer after adding it. Defaults to True.
            visible (bool, optional): Whether the layer should be visible when
                first added. Defaults to True.
            array_args (dict, optional): Additional keyword arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
            method (str, optional): Method to use for wavelength interpolation
                when selecting bands. Options may include "nearest", "linear",
                etc. Defaults to "nearest".
            **kwargs: Additional keyword arguments passed to `add_raster`.
        """
        if array_args is None:
            array_args = {}

        if isinstance(source, (str, os.PathLike)):
            xds = read_prisma(source)
        else:
            xds = source

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            temp_path = tmp.name

        prisma_to_image(xds, wavelengths=wavelengths, method=method, output=temp_path)

        self.add_raster(
            temp_path,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            array_args=array_args,
            **kwargs,
        )

        self.cog_layer_dict[layer_name]["xds"] = xds
        self.cog_layer_dict[layer_name]["hyper"] = "PRISMA"

    def add_enmap(
        self,
        source,
        wavelengths=None,
        indexes=None,
        colormap=None,
        vmin=0,
        vmax=0.5,
        nodata=np.nan,
        attribution=None,
        layer_name="EnMAP",
        zoom_to_layer=True,
        visible=True,
        array_args=None,
        method="nearest",
        **kwargs,
    ):
        """Add an EnMAP dataset to the map.

        This function reads an EnMAP hyperspectral dataset, optionally selects
        specific wavelengths, converts the data to an image, and adds it as a
        raster layer to the map. The dataset can be provided as a file path or as
        an xarray Dataset.

        Args:
            source (str or xarray.Dataset): The path to the EnMAP file or an
                in-memory xarray Dataset containing EnMAP data.
            wavelengths (list or np.ndarray, optional): Specific wavelengths to
                select from the dataset. If None, all wavelengths are used.
                Defaults to None.
            indexes (int or list, optional): The band(s) to display. Band
                indexing starts at 1. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band.
            vmin (float, optional): The minimum value for color mapping when
                plotting a single band. Defaults to 0.
            vmax (float, optional): The maximum value for color mapping when
                plotting a single band. Defaults to 0.5.
            nodata (float, optional): Value in the raster to interpret as
                no-data. Defaults to np.nan.
            attribution (str, optional): Attribution for the source raster.
                Defaults to None.
            layer_name (str, optional): The name to assign to the map layer.
                Defaults to "EnMAP".
            zoom_to_layer (bool, optional): Whether to zoom the map to the
                extent of the layer after adding it. Defaults to True.
            visible (bool, optional): Whether the layer should be visible when
                first added. Defaults to True.
            array_args (dict, optional): Additional keyword arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
            method (str, optional): Method to use for wavelength interpolation
                when selecting bands. Defaults to "nearest".
            **kwargs: Additional keyword arguments passed to `add_raster`.
        """
        if array_args is None:
            array_args = {}

        if isinstance(source, str):
            xds = read_enmap(source, wavelengths=wavelengths, method=method)
        else:
            xds = source

        with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
            temp_path = tmp.name

        enmap_to_image(xds, wavelengths=wavelengths, method=method, output=temp_path)

        self.add_raster(
            temp_path,
            indexes=indexes,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            nodata=nodata,
            attribution=attribution,
            layer_name=layer_name,
            zoom_to_layer=zoom_to_layer,
            visible=visible,
            array_args=array_args,
            **kwargs,
        )

        self.cog_layer_dict[layer_name]["xds"] = xds
        self.cog_layer_dict[layer_name]["hyper"] = "EnMAP"

    def add_tanager(
        self,
        source,
        bands=None,
        wavelengths=None,
        indexes=None,
        colormap=None,
        vmin=0,
        vmax=120,
        nodata=np.nan,
        attribution=None,
        layer_name="Tanager",
        zoom_to_layer=True,
        visible=True,
        method="nearest",
        asset="ortho_radiance_hdf5",
        visual_asset="ortho_visual",
        array_args=None,
        **kwargs,
    ):
        """Add a Tanager dataset to the map.
            If you are using this function in JupyterHub on a remote server
                (e.g., Binder, Microsoft Planetary Computer) and
            if the raster does not render properly, try installing
                jupyter-server-proxy using `pip install jupyter-server-proxy`,
            then running the following code before calling this function. For
                more info, see https://bit.ly/3JbmF93.

            import os
            os.environ['LOCALTILESERVER_CLIENT_PREFIX'] = 'proxy/{port}'

        Args:
            source (str or dict): The path to a Tanager HDF5 file, a Tanager
                STAC item URL, a Planet STAC browser item URL, a STAC item
                dictionary, or an xarray.Dataset.
            asset (str, optional): HDF5 STAC asset key to download when
                ``source`` is a STAC item. Defaults to
                ``"ortho_radiance_hdf5"``.
            visual_asset (str, optional): STAC COG asset key used for the map
                layer when ``source`` is a STAC item. Defaults to
                ``"ortho_visual"``. Set to None to render from the HDF5 data.
            bands (list, optional): The band indices to select. Defaults to None.
            wavelengths (list, optional): The wavelength values to select. Takes priority over bands. Defaults to None.
            colormap (str, optional): The name of the colormap from `matplotlib`
                to use when plotting a single band. See
                    https://matplotlib.org/stable/gallery/color/colormap_reference.html.
                    Default is greyscale.
            vmin (float, optional): The minimum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            vmax (float, optional): The maximum value to use when colormapping
                the palette when plotting a single band. Defaults to None.
            nodata (float, optional): The value from the band to use to interpret
                as not valid data. Defaults to None.
            attribution (str, optional): Attribution for the source raster. This
                defaults to a message about it being a local file.. Defaults to None.
            layer_name (str, optional): The layer name to use. Defaults to 'EMIT'.
            zoom_to_layer (bool, optional): Whether to zoom to the extent of the
                layer. Defaults to True.
            visible (bool, optional): Whether the layer is visible. Defaults to True.
            array_args (dict, optional): Additional arguments to pass to
                `array_to_memory_file` when reading the raster. Defaults to {}.
        """

        if array_args is None:
            array_args = {}

        stac_source = None
        if isinstance(source, dict) or (
            isinstance(source, str)
            and source.startswith("http")
            and "/data/stac/" in source
            and ".json" in source
        ):
            stac_source = source
            source = read_tanager_stac(source, asset=asset)
        elif isinstance(source, str):
            source = read_tanager(source)

        selected_wavelengths = []
        if wavelengths is not None:
            selected_wavelengths = wavelengths
        elif bands is not None:
            for band in bands:
                if isinstance(band, (int, np.integer)) or (
                    isinstance(band, float) and band < 500
                ):
                    # Treat as band index
                    selected_wavelengths.append(
                        source.coords["wavelength"].values[int(band)]
                    )
                else:
                    # Treat as wavelength value
                    selected_wavelengths.append(band)

        else:
            selected_wavelengths = [876.3, 675.88, 625.83]

        if isinstance(selected_wavelengths, list) and len(selected_wavelengths) > 1:
            colormap = None

        try:
            if stac_source is not None and visual_asset is not None:
                image = get_tanager_asset_url(stac_source, asset=visual_asset)
                cog_kwargs = kwargs.copy()
                if indexes is not None:
                    cog_kwargs["bidx"] = indexes
                self.add_cog_layer(
                    image,
                    name=layer_name,
                    attribution=attribution or "",
                    shown=visible,
                    zoom_to_layer=zoom_to_layer,
                    **cog_kwargs,
                )
            else:
                image = tanager_to_image(
                    source, wavelengths=selected_wavelengths, method=method
                )
                self.add_raster(
                    image,
                    indexes=indexes,
                    colormap=colormap,
                    vmin=vmin,
                    vmax=vmax,
                    nodata=nodata,
                    attribution=attribution,
                    layer_name=layer_name,
                    zoom_to_layer=zoom_to_layer,
                    visible=visible,
                    array_args=array_args,
                    **kwargs,
                )

            self.cog_layer_dict[layer_name]["xds"] = source
            self.cog_layer_dict[layer_name]["vmax"] = vmax
            self.cog_layer_dict[layer_name]["vmin"] = vmin
            self.cog_layer_dict[layer_name]["hyper"] = "TANAGER"
            self._update_band_names(layer_name, selected_wavelengths)
        except Exception as e:
            print(e)

    def add_tanager_footprints(
        self,
        bbox=None,
        temporal=None,
        collections=None,
        count=-1,
        query=None,
        cloud_percent=None,
        catalog_url=None,
        output=None,
        crs="EPSG:4326",
        unique=True,
        timeout=30,
        layer_name="Tanager footprints",
        style=None,
        hover_style=None,
        style_callback=None,
        fill_colors=None,
        info_mode="on_hover",
        zoom_to_layer=True,
        **kwargs,
    ):
        """Add Tanager STAC item footprints to the map.

        Args:
            bbox (list, optional): Bounding box ``[xmin, ymin, xmax, ymax]`` in
                EPSG:4326.
            temporal (str or tuple, optional): Date/time range as
                ``"start/end"``, ``"start,end"``, or ``(start, end)``.
            collections (str or list, optional): Tanager collection ids or
                titles. Defaults to all collections.
            count (int, optional): Maximum number of matching STAC item records
                to inspect. ``-1`` means all. Defaults to ``-1``.
            query (str, optional): Case-insensitive text search against item id,
                title, description, and location description.
            cloud_percent (float, optional): Maximum item ``cloud_percent``.
            catalog_url (str, optional): Tanager STAC catalog URL.
            output (str, optional): File path to save the footprint
                GeoDataFrame.
            crs (str, optional): CRS for the returned GeoDataFrame. Defaults to
                ``"EPSG:4326"``.
            unique (bool, optional): Deduplicate scenes that appear in multiple
                thematic collections. Defaults to True.
            timeout (int, optional): HTTP request timeout in seconds. Defaults
                to 30.
            layer_name (str, optional): Map layer name. Defaults to
                ``"Tanager footprints"``.
            style (dict, optional): Polygon style dictionary.
            hover_style (dict, optional): Polygon hover style dictionary.
            style_callback (callable, optional): Per-feature style callback.
            fill_colors (list, optional): Random fill colors passed to leafmap.
            info_mode (str, optional): ``"on_hover"`` or ``"on_click"``.
                Defaults to ``"on_hover"``.
            zoom_to_layer (bool, optional): Whether to zoom to the footprints.
                Defaults to True.
            **kwargs: Additional exact-match STAC property filters and keyword
                arguments passed to ``leafmap.Map.add_gdf``.

        Returns:
            geopandas.GeoDataFrame: The footprint GeoDataFrame added to the map.
        """
        if style is None:
            style = {
                "color": "#00A6D6",
                "weight": 2,
                "fillColor": "#00A6D6",
                "fillOpacity": 0.08,
            }
        if hover_style is None:
            hover_style = {"weight": 4, "fillOpacity": 0.18}

        search_kwargs = {}
        add_gdf_kwargs = {}
        add_gdf_keys = {"encoding", "marker", "marker_cluster"}
        for key, value in kwargs.items():
            if key in add_gdf_keys:
                add_gdf_kwargs[key] = value
            else:
                search_kwargs[key] = value

        if catalog_url is None:
            gdf = tanager_footprints(
                bbox=bbox,
                temporal=temporal,
                collections=collections,
                count=count,
                query=query,
                cloud_percent=cloud_percent,
                output=output,
                crs=crs,
                unique=unique,
                timeout=timeout,
                **search_kwargs,
            )
        else:
            gdf = tanager_footprints(
                bbox=bbox,
                temporal=temporal,
                collections=collections,
                count=count,
                query=query,
                cloud_percent=cloud_percent,
                catalog_url=catalog_url,
                output=output,
                crs=crs,
                unique=unique,
                timeout=timeout,
                **search_kwargs,
            )

        self.add_gdf(
            gdf,
            layer_name=layer_name,
            style=style,
            hover_style=hover_style,
            style_callback=style_callback,
            fill_colors=fill_colors,
            info_mode=info_mode,
            zoom_to_layer=zoom_to_layer,
            **add_gdf_kwargs,
        )
        return gdf

    def add_hyper(self, xds, dtype, wvl_indexes=None, **kwargs):
        """Add a hyperspectral dataset to the map.

        Args:
            xds (str): The Xarray dataset containing the hyperspectral data.
            dtype (str): The type of the hyperspectral dataset. Can be one of
                "EMIT", "PACE", "DESIS", "NEON", "AVIRIS".
            **kwargs: Additional keyword arguments to pass to the corresponding
                add function.
        """

        if wvl_indexes is not None:
            if dtype == "XARRAY":
                kwargs["indexes"] = [i + 1 for i in wvl_indexes]
            else:
                if "wavelength" in xds.dims:
                    kwargs["wavelengths"] = (
                        xds.isel(wavelength=wvl_indexes)
                        .coords["wavelength"]
                        .values.tolist()
                    )
                else:
                    kwargs["bands"] = wvl_indexes

        if dtype == "EMIT":
            self.add_emit(xds, **kwargs)
        elif dtype == "PACE":
            self.add_pace(xds, **kwargs)
        elif dtype == "DESIS":
            self.add_desis(xds, **kwargs)
        elif dtype == "NEON":
            self.add_neon(xds, **kwargs)
        elif dtype == "AVIRIS":
            self.add_aviris(xds, **kwargs)
        elif dtype == "TANAGER":
            self.add_tanager(xds, **kwargs)
        elif dtype == "XARRAY":
            kwargs.pop("wavelengths", None)
            self.add_dataset(xds, **kwargs)

    def set_plot_options(
        self,
        add_marker_cluster=False,
        plot_type=None,
        overlay=False,
        position="bottomright",
        min_width=None,
        max_width=None,
        min_height=None,
        max_height=None,
        **kwargs,
    ):
        """Sets plotting options.

        Args:
            add_marker_cluster (bool, optional): Whether to add a marker cluster.
                Defaults to False.
            sample_scale (float, optional):  A nominal scale in meters of the
                projection to sample in . Defaults to None.
            plot_type (str, optional): The plot type can be one of "None", "bar",
                "scatter" or "hist". Defaults to None.
            overlay (bool, optional): Whether to overlay plotted lines on the
                figure. Defaults to False.
            position (str, optional): Position of the control, can be
                ‘bottomleft’, ‘bottomright’, ‘topleft’, or ‘topright’. Defaults
                to 'bottomright'.
            min_width (int, optional): Min width of the widget (in pixels), if
                None it will respect the content size. Defaults to None.
            max_width (int, optional): Max width of the widget (in pixels), if
                None it will respect the content size. Defaults to None.
            min_height (int, optional): Min height of the widget (in pixels), if
                None it will respect the content size. Defaults to None.
            max_height (int, optional): Max height of the widget (in pixels), if
                None it will respect the content size. Defaults to None.

        """
        plot_options_dict = {}
        plot_options_dict["add_marker_cluster"] = add_marker_cluster
        plot_options_dict["plot_type"] = plot_type
        plot_options_dict["overlay"] = overlay
        plot_options_dict["position"] = position
        plot_options_dict["min_width"] = min_width
        plot_options_dict["max_width"] = max_width
        plot_options_dict["min_height"] = min_height
        plot_options_dict["max_height"] = max_height

        for key in kwargs:
            plot_options_dict[key] = kwargs[key]

        self._plot_options = plot_options_dict

        if not hasattr(self, "_plot_marker_cluster"):
            self._plot_marker_cluster = ipyleaflet.MarkerCluster(name="Marker Cluster")

        if add_marker_cluster and (self._plot_marker_cluster not in self.layers):
            self.add(self._plot_marker_cluster)

    def spectral_to_df(self, **kwargs):
        """Converts the spectral data to a pandas DataFrame.

        Returns:
            pd.DataFrame: The spectral data as a pandas DataFrame.
        """
        import pandas as pd

        df = pd.DataFrame(self._spectral_data, **kwargs)
        return df

    def spectral_to_gdf(self, **kwargs):
        """Converts the spectral data to a GeoPandas GeoDataFrame.

        Returns:
            gpd.DataFrame: The spectral data as a pandas DataFrame.
        """
        import geopandas as gpd
        from shapely.geometry import Point

        df = self.spectral_to_df()

        if len(df) == 0:
            return df

        # Step 1: Extract the coordinates from the columns
        if "wavelength" in df.columns:
            df = df.rename(columns={"wavelength": "latlon"})
        elif "wavelengths" in df.columns:
            df = df.rename(columns={"wavelengths": "latlon"})
        coordinates = [col.strip("()").split() for col in df.columns[1:]]
        coords = [(float(lat), float(lon)) for lat, lon in coordinates]

        # Step 2: Create Point geometries for each coordinate
        points = [Point(lon, lat) for lat, lon in coords]

        # Step 3: Create a GeoDataFrame
        df_transposed = df.set_index("latlon").T

        # Convert the column names to strings to ensure compatibility with GeoJSON
        df_transposed.columns = df_transposed.columns.astype(str)

        # Create the GeoDataFrame
        gdf = gpd.GeoDataFrame(df_transposed, geometry=points, **kwargs)

        # Set the coordinate reference system (CRS)
        gdf = gdf.set_geometry("geometry").set_crs("EPSG:4326")

        return gdf

    def spectral_to_csv(self, filename, index=True, **kwargs):
        """Saves the spectral data to a CSV file.

        Args:
            filename (str): The output CSV file.
            index (bool, optional): Whether to write the index. Defaults to True.
        """
        df = self.spectral_to_df()
        df = df.rename_axis("band")
        df.to_csv(filename, index=index, **kwargs)

    def _update_band_names(self, layer_name, wavelengths):

        # Function to find the nearest indices
        def find_nearest_indices(
            dataarray, selected_wavelengths, dim_name="wavelength"
        ):
            indices = []
            for wavelength in selected_wavelengths:
                if dim_name == "band":
                    nearest_wavelength = dataarray.sel(
                        band=wavelength, method="nearest"
                    )
                else:
                    nearest_wavelength = dataarray.sel(
                        wavelength=wavelength, method="nearest"
                    )
                nearest_wavelength_index = nearest_wavelength[dim_name].item()
                nearest_index = (
                    dataarray[dim_name].values.tolist().index(nearest_wavelength_index)
                )
                indices.append(nearest_index + 1)
            return indices

        if "xds" in self.cog_layer_dict[layer_name]:
            xds = self.cog_layer_dict[layer_name]["xds"]
            if xds is None:
                return
            dim_name = "wavelength"

            if "band" in xds:
                dim_name = "band"

            band_count = xds.sizes[dim_name]
            band_names = ["b" + str(band) for band in range(1, band_count + 1)]
            self.cog_layer_dict[layer_name]["band_names"] = band_names

            if wavelengths is None:
                return

            try:
                indexes = find_nearest_indices(xds, wavelengths, dim_name=dim_name)
                vis_bands = ["b" + str(index) for index in indexes]
                self.cog_layer_dict[layer_name]["indexes"] = indexes
                self.cog_layer_dict[layer_name]["vis_bands"] = vis_bands
            except Exception as e:
                print(e)

    def add_field_data(
        self,
        data: Union[str],
        x_col: str = "wavelength",
        y_col_prefix: str = "(",
        x_label: str = "Wavelengths (nm)",
        y_label: str = "Reflectance",
        use_marker_cluster: bool = True,
        min_width: int = 400,
        max_width: int = 600,
        min_height: int = 200,
        max_height: int = 250,
        layer_name: str = "Marker Cluster",
        **kwargs,
    ):
        """
        Displays field data on a map with interactive markers and popups showing time series data.

        Args:
            data (Union[str, pd.DataFrame]): Path to the CSV file or a pandas DataFrame containing the data.
            x_col (str): Column name to use for the x-axis of the charts. Default is "wavelength".
            y_col_prefix (str): Prefix to identify the columns that contain the location-specific data. Default is "(".
            x_label (str): Label for the x-axis of the charts. Default is "Wavelengths (nm)".
            y_label (str): Label for the y-axis of the charts. Default is "Reflectance".
            use_marker_cluster (bool): Whether to use marker clustering. Default is True.
            min_width (int): Minimum width of the popup. Default is 400.
            max_width (int): Maximum width of the popup. Default is 600.
            min_height (int): Minimum height of the popup. Default is 200.
            max_height (int): Maximum height of the popup. Default is 250.
            layer_name (str): Name of the marker cluster layer. Default is "Marker Cluster".

        Returns:
            Map: An ipyleaflet Map with the added markers and popups.
        """
        show_field_data(
            data,
            x_col,
            y_col_prefix,
            x_label=x_label,
            y_label=y_label,
            use_marker_cluster=use_marker_cluster,
            min_width=min_width,
            max_width=max_width,
            min_height=min_height,
            max_height=max_height,
            layer_name=layer_name,
            m=self,
            **kwargs,
        )
