# SPDX-FileCopyrightText: 2026 Bingqing Liu
# SPDX-License-Identifier: CC-BY-4.0
# Adapted from bingqing-liu/Coastal-Water-Quality (06fe425).

"""Interactive native-pixel spectra for ACOLITE EMIT Level-2 Water files."""

import base64
import re
import warnings
from io import BytesIO

import numpy as np
from ipyleaflet import CircleMarker, ImageOverlay
from ipywidgets import HTML, HBox, Image, Layout, VBox
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image as PILImage
from scipy.spatial import cKDTree

from ._emit_l2w_rgb import netcdf4_dataset, rgb_on_l2w, rrs_preview_band

_EARTH_RADIUS_M = 6_371_008.8


def _float_array(value):
    return np.ma.filled(value.astype("float32"), np.nan)


def _xyz(lat, lon):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )


class _Scene:
    def __init__(self, path, wavelength=559, *, msi_wavelengths=None):
        self.path = path
        Dataset = netcdf4_dataset()

        with Dataset(path) as ds:
            self.lat = _float_array(ds["lat"][:])
            self.lon = _float_array(ds["lon"][:])
            bands = []
            for name in ds.variables:
                match = re.fullmatch(r"Rrs_(\d+(?:\.\d+)?)", name)
                if match and 400 <= float(match[1]) <= 900:
                    bands.append((float(match[1]), name))
            if not bands:
                raise ValueError("No native Rrs bands between 400 and 900 nm.")
            waves, self.variables = zip(*sorted(bands))
            self.wavelengths = np.asarray(waves)
            if msi_wavelengths is None:
                self.mode = "emit"
                self.green_nm, green = min(bands, key=lambda band: abs(band[0] - 559))
                self.green = _float_array(ds[green][:])
                self.preview_nm, preview = rrs_preview_band(ds, wavelength)
                self.preview = (
                    self.green if preview == green else _float_array(ds[preview][:])
                )
            else:
                self._set_msi_bands(
                    msi_wavelengths, lambda i: _float_array(ds[self.variables[i]][:])
                )

        self._index_pixels()

    def _set_msi_bands(self, requested, read_band):
        """Load distinct native MSI bands no more than 5 nm from the request.

        Args:
            requested (array-like): One wavelength or three RGB wavelengths.
            read_band (callable): Read the native grid at a wavelength index.

        Raises:
            ValueError: If a band is missing or RGB bands are not distinct.
        """
        tolerance_nm = 5
        idx = []
        for wave in requested:
            i = int(np.abs(self.wavelengths - wave).argmin())
            nearest = self.wavelengths[i]
            if abs(nearest - wave) > tolerance_nm:
                raise ValueError(
                    f"No native Rrs band within {tolerance_nm} nm of {wave:g} nm "
                    f"(nearest: {nearest:g} nm)."
                )
            idx.append(i)
        if len(set(idx)) != len(idx):
            raise ValueError("Choose three distinct native Rrs bands for RGB.")
        if len(idx) == 3:
            self.mode = "msi_rgb"
            self.rgb_nm = tuple(float(self.wavelengths[i]) for i in idx)
            self.rgb_bands = tuple(read_band(i) for i in idx)
        else:
            self.mode = "msi_band"
            self.preview_nm = float(self.wavelengths[idx[0]])
            self.preview = read_band(idx[0])

    def _index_pixels(self):
        """Validate the native grid and index geolocated pixels for clicks.

        The scene mode decides which bands define a valid pixel: ``"emit"``
        uses positive green-band Rrs, ``"msi_band"`` positive Rrs in the
        displayed band, and ``"msi_rgb"`` finite Rrs in all three RGB bands.
        Negative Rrs is kept in RGB mode, where it draws as black.

        Raises:
            ValueError: If the grids do not match or no pixel is valid.
        """
        if self.mode == "msi_rgb":
            fields = self.rgb_bands
        elif self.mode == "emit":
            fields = (self.green, self.preview)
        else:
            fields = (self.preview,)
        if (
            self.lat.ndim != 2
            or self.lat.shape != self.lon.shape
            or any(self.lat.shape != field.shape for field in fields)
        ):
            raise ValueError("Expected 2-D lat, lon, and Rrs on the same native grid.")
        self.geo = np.isfinite(self.lat) & np.isfinite(self.lon) & (abs(self.lat) <= 90)
        if self.mode == "msi_rgb":
            self.valid = self.geo.copy()
            for band in self.rgb_bands:
                self.valid &= np.isfinite(band)
            message = "No pixels with valid Rrs in all three RGB bands."
        elif self.mode == "emit":
            self.valid = self.geo & np.isfinite(self.green) & (self.green > 0)
            message = "No pixels with positive finite green-band Rrs."
        else:
            self.valid = self.geo & np.isfinite(self.preview) & (self.preview > 0)
            message = f"No positive finite Rrs at {self.preview_nm:g} nm to plot."
        if not self.valid.any():
            raise ValueError(message)
        # Index all geolocated pixels, including masked ones. A click must not
        # jump to a nearby valid pixel simply because the nearest is masked.
        self.flat = np.flatnonzero(self.geo)
        self.tree = cKDTree(_xyz(self.lat[self.geo], self.lon[self.geo]))

    @classmethod
    def from_dataset(cls, dataset, wavelength=559, *, msi_wavelengths=None):
        """Build a scene from a Dataset returned by an ACOLITE L2W reader.

        Args:
            dataset (xarray.Dataset): Output of ``read_emit_l2w`` or
                ``read_msi_l2w`` with an ``Rrs`` cube and 2-D ``lat``/``lon``.
            wavelength (float): Preview wavelength in nm for EMIT scenes.
            msi_wavelengths (array-like, optional): One wavelength or three
                RGB wavelengths in nm for Sentinel-2 MSI scenes.

        Returns:
            _Scene: The scene, indexed for spectral clicks.

        Raises:
            ValueError: If no Rrs band lies in 400-900 nm or a requested MSI
                band is unavailable.
        """
        scene = cls.__new__(cls)
        scene.dataset = dataset
        scene.path = dataset.encoding.get("source")
        scene.lat = dataset.lat.values
        scene.lon = dataset.lon.values
        # Align the cube with the 2-D geolocation so band slices match lat/lon.
        data = (
            dataset.Rrs.transpose(*dataset.lat.dims, "wavelength")
            .sortby("wavelength")
            .sel(wavelength=slice(400, 900))
        )
        if not data.sizes["wavelength"]:
            raise ValueError("No native Rrs bands between 400 and 900 nm.")
        scene.wavelengths = data.wavelength.values
        if msi_wavelengths is None:
            scene.mode = "emit"
            green = data.sel(wavelength=559, method="nearest")
            preview = data.sel(wavelength=wavelength, method="nearest")
            scene.preview_nm = float(preview.wavelength)
            scene.green = green.values
            scene.preview = preview.values
        else:
            scene._set_msi_bands(
                msi_wavelengths, lambda i: data.isel(wavelength=i).values
            )
        scene._index_pixels()
        return scene

    def _background(self):
        """Return the cached same-scene RGBA background, or None if unusable.

        The RGB underlay is optional: a missing sibling file is skipped quietly,
        and an incompatible one (other grid, other scene, missing bands) is
        skipped with a warning so the Rrs layer still renders.

        Returns:
            numpy.ndarray or None: RGBA uint8 image on the native L2W grid.
        """
        if not hasattr(self, "_rgba"):
            self._rgba = None
            if self.path is not None:
                try:
                    self._rgba = rgb_on_l2w(self.path)
                except FileNotFoundError:
                    pass
                except (ValueError, KeyError, OSError, ImportError) as error:
                    warnings.warn(f"Skipping the RGB background: {error}", stacklevel=3)
        return self._rgba

    def pick(self, lat, lon, max_distance_m):
        distance, index = self.tree.query(_xyz([lat], [lon])[0])
        row, col = np.unravel_index(self.flat[index], self.lat.shape)
        if distance * _EARTH_RADIUS_M > max_distance_m or not self.valid[row, col]:
            return None
        if hasattr(self, "dataset"):
            pixel = dict(zip(self.dataset.lat.dims, (row, col)))
            rrs = self.dataset.Rrs.isel(pixel).sel(wavelength=self.wavelengths).values
        else:
            Dataset = netcdf4_dataset()

            with Dataset(self.path) as ds:
                rrs = [
                    _float_array(ds[name][row, col]).item() for name in self.variables
                ]
        return row, col, np.array(rrs)

    def overlay_data(
        self,
        max_distance_m,
        colormap="viridis",
        vmin=None,
        vmax=None,
        *,
        use_background=True,
    ):
        if not np.isfinite(max_distance_m) or max_distance_m <= 0:
            raise ValueError("max_distance_m must be positive and finite.")
        lat, lon = self.lat[self.geo], self.lon[self.geo]
        # Keep dateline-crossing swaths continuous in the viewport.
        origin = float(lon[0])
        lon = (lon - origin + 180) % 360 - 180 + origin
        pad = 0.001
        south, north = max(-85.05, float(lat.min()) - pad), min(
            85.05, float(lat.max()) + pad
        )
        west, east = float(lon.min()) - pad, float(lon.max()) + pad
        if south >= north:
            raise ValueError("Scene is outside the Web Mercator display extent.")
        # Leaflet's image is linear in Web Mercator, not in latitude.
        y = np.arcsinh(np.tan(np.deg2rad([north, south])))
        lat_grid = np.rad2deg(np.arctan(np.sinh(np.linspace(*y, 640))))
        xx, yy = np.meshgrid(np.linspace(west, east, 640), lat_grid)
        d, index = self.tree.query(_xyz(yy.ravel(), xx.ravel()), workers=-1)
        pixels = self.flat[index].reshape(xx.shape)
        in_scene = d.reshape(xx.shape) * _EARTH_RADIUS_M <= max_distance_m
        if self.mode == "msi_rgb":
            colors = np.stack(
                [band.ravel()[pixels] for band in self.rgb_bands], axis=-1
            )
            valid = self.valid.ravel()[pixels] & in_scene
            if not valid.any():
                raise ValueError("No pixels with valid Rrs in all three RGB bands.")
            low, high = 0.0 if vmin is None else vmin, 0.02 if vmax is None else vmax
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("Color limits must be finite with vmin < vmax.")
            rgba = np.zeros((*pixels.shape, 4), dtype=np.uint8)
            rgba[valid, :3] = np.rint(
                255 * np.clip((colors[valid] - low) / (high - low), 0, 1)
            ).astype(np.uint8)
            rgba[valid, 3] = 255
            buffer = BytesIO()
            PILImage.fromarray(rgba).save(buffer, format="PNG")
            return (
                _png_uri(buffer.getvalue()),
                ((south, west), (north, east)),
                low,
                high,
            )
        shown = self.preview.ravel()[pixels]
        preview_valid = self.valid & np.isfinite(self.preview) & (self.preview > 0)
        if not preview_valid.any():
            raise ValueError(
                f"No positive finite Rrs at {self.preview_nm:g} nm to plot."
            )
        valid = preview_valid.ravel()[pixels] & in_scene
        low, high = np.percentile(self.preview[preview_valid], [2, 98])
        if vmin is not None or vmax is not None:
            low = low if vmin is None else vmin
            high = high if vmax is None else vmax
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("Color limits must be finite with vmin < vmax.")
        scale = (shown - low) / (high - low) if high > low else np.full_like(shown, 0.5)
        rgba = self._background() if use_background else None
        if rgba is None:
            rgba = np.zeros((*pixels.shape, 4), dtype=np.uint8)
        else:
            rgba = rgba.reshape(-1, 4)[pixels].copy()
        rgba[~in_scene, 3] = 0
        colors = colormaps[colormap](np.clip(scale, 0, 1))[..., :3] * 255
        blend = np.where(rgba[..., 3, None] > 0, 0.78, 1.0)[valid]
        rgba[valid, :3] = (
            blend * colors[valid] + (1 - blend) * rgba[valid, :3]
        ).astype("uint8")
        rgba[valid, 3] = 255
        buffer = BytesIO()
        PILImage.fromarray(rgba).save(buffer, format="PNG")
        return _png_uri(buffer.getvalue()), ((south, west), (north, east)), low, high


_NO_RRS = "No valid Rrs at this pixel. Choose a colored water pixel."


def _png_uri(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


class _SpectrumClicks:
    def __init__(self, scene, max_distance_m, xlim):
        self.scene = scene
        self.max_distance_m = max_distance_m
        self.xlim = xlim
        self.current = self.reference = None

    def read(self, lat, lon):
        hit = self.scene.pick(lat, lon, self.max_distance_m)
        if hit is None:
            return None
        row, col, y = hit
        index = (row, col)
        if self.current is not None and self.current[0] != index:
            self.reference = self.current
        self.current = (index, y)
        scene = self.scene
        pixel_lon = float(scene.lon[row, col])
        loc = (float(scene.lat[row, col]), (pixel_lon - lon + 180) % 360 - 180 + lon)
        status = (
            f"{loc[0]:.5f}, {pixel_lon:.5f} | "
            f"native row {row}, column {col} (zero-based)"
        )
        fig = Figure(figsize=(5.2, 3.3), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        if self.reference is not None:
            ax.plot(
                scene.wavelengths,
                self.reference[1],
                "--",
                lw=1.3,
                color="#487991",
                label="Previous pixel",
            )
        ax.plot(
            scene.wavelengths,
            y,
            "o-",
            ms=2.3,
            lw=1.3,
            color="#bd4f21",
            label="Selected pixel",
        )
        ax.set(xlim=self.xlim, xlabel="Wavelength (nm)", ylabel=r"Rrs (sr$^{-1}$)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=125)
        return status, buffer.getvalue(), loc


def rrs_spectrum_map(l2w, *, wavelength=559, max_distance_m=130, xlim=(400, 900)):
    """Return a HyperCoast widget for JupyterLab, using native ACOLITE spectra."""
    scene = _Scene(l2w, wavelength=wavelength)
    uri, bounds, low, high = scene.overlay_data(max_distance_m)
    (south, west), (north, east) = bounds
    center = ((south + north) / 2, (west + east) / 2)
    span = max(north - south, (east - west) * np.cos(np.deg2rad(center[0])))
    zoom = int(np.clip(np.floor(np.log2(400 / span)), 1, 15))
    from .hypercoast import Map

    m = Map(center=center, zoom=zoom)
    m.add_basemap("SATELLITE")
    m.layout = Layout(width="100%", height="370px")
    m.add_layer(
        ImageOverlay(
            url=uri, bounds=bounds, name=f"ACOLITE L2W Rrs at {scene.preview_nm:g} nm"
        )
    )
    pin = CircleMarker(location=center, radius=7, color="#c45a24", fill_opacity=0.35)
    bar = HTML(
        f'<div style="height:8px;background:linear-gradient(90deg,#440154,#3b528b,'
        f'#21918c,#5ec962,#fde725)"></div><div style="display:flex;justify-content:space-between">'
        f"<span>{low:.3g}</span><span>Rrs at {scene.preview_nm:g} nm (sr⁻¹)</span><span>{high:.3g}</span></div>"
    )
    status = HTML("Click a colored water pixel.")
    plot = Image(format="png", layout=Layout(width="100%"))
    request = _SpectrumClicks(scene, max_distance_m, xlim)

    def on_click(**event):
        if event.get("type") != "click":
            return
        hit = request.read(*event["coordinates"])
        if hit is None:
            if pin in m.layers:
                m.remove_layer(pin)
            status.value, plot.value = _NO_RRS, b""
            return
        status.value, plot.value, pin.location = hit
        if pin not in m.layers:
            m.add_layer(pin)

    m.on_interaction(on_click)
    panel = VBox([m, bar], layout=Layout(flex="1 1 350px", min_width="0"))
    return HBox(
        [panel, VBox([status, plot], layout=Layout(flex="1 1 340px", min_width="0"))],
        layout=Layout(flex_flow="row wrap", width="100%"),
    )


def colab_rrs_spectrum_map(l2w, *, wavelength=559, max_distance_m=130, xlim=(400, 900)):
    """Render click-to-spectrum in a Colab output, without a custom widget extension."""
    import json
    from uuid import uuid4

    from google.colab import output
    from IPython.display import HTML as DisplayHTML
    from IPython.display import JSON, display

    scene = _Scene(l2w, wavelength=wavelength)
    uri, bounds, low, high = scene.overlay_data(max_distance_m)
    request = _SpectrumClicks(scene, max_distance_m, xlim)
    (south, west), (north, east) = bounds
    # The PNG is square; give the <img> the Web Mercator aspect of its bounds.
    mercator_height = np.arcsinh(np.tan(np.deg2rad(north))) - np.arcsinh(
        np.tan(np.deg2rad(south))
    )
    aspect = np.deg2rad(east - west) / mercator_height
    name = "hypercoast.emit_l2w_spectrum_" + uuid4().hex
    element = name.replace(".", "_")

    def lookup(lat, lon):
        # Only coordinates sent by the displayed browser map are needed.
        if not (np.isfinite(lat) and np.isfinite(lon)):
            return JSON({"status": "Invalid coordinates."})
        hit = request.read(float(lat), float(lon))
        if hit is None:
            return JSON({"status": _NO_RRS})
        status, png, location = hit
        return JSON({"status": status, "plot": _png_uri(png), "location": location})

    output.register_callback(name, lookup)
    html = f"""
    <div id="{element}" style="display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start;">
      <div style="flex:1 1 330px;max-width:530px;">
        <div style="position:relative;">
          <img data-map alt="Click the EMIT water image to inspect Rrs"
               src="{uri}" style="width:100%;aspect-ratio:{aspect:.6f};display:block;cursor:crosshair;">
          <span data-pin hidden style="position:absolute;width:12px;height:12px;border-radius:100%;
             border:2px solid #fff;box-shadow:0 0 0 2px #b94210;pointer-events:none;
             transform:translate(-50%,-50%);"></span>
        </div>
        <div style="height:8px;margin-top:9px;background:linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725);"></div>
        <div style="display:flex;justify-content:space-between;">
          <span>{low:.3g}</span><span>Rrs at {scene.preview_nm:g} nm (sr⁻¹)</span><span>{high:.3g}</span>
        </div>
      </div>
      <div style="flex:1 1 330px;min-width:0;">
        <p data-status aria-live="polite">Click a water pixel on the map.</p>
        <img data-plot hidden alt="Unsmoothed ACOLITE L2W spectrum" style="width:100%;max-width:580px;">
      </div>
    </div>"""
    js = _COLAB_CLICKS.replace("__CONFIG__", json.dumps([element, name, bounds]))
    display(DisplayHTML(html))
    output.eval_js(js, ignore_result=True)


_COLAB_CLICKS = """
(() => {
  const [id, endpoint, [[south, west], [north, east]]] = __CONFIG__;
  const root = document.getElementById(id);
  const image = root.querySelector('[data-map]');
  const pin = root.querySelector('[data-pin]');
  const plot = root.querySelector('[data-plot]');
  const status = root.querySelector('[data-status]');
  const rad = Math.PI / 180;
  const project = lat => Math.asinh(Math.tan(lat * rad));
  const y0 = project(north), y1 = project(south);
  let pending = false;
  image.addEventListener('click', async event => {
    if (pending) return;
    const box = image.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width;
    const y = (event.clientY - box.top) / box.height;
    const lat = Math.atan(Math.sinh(y0 + y * (y1 - y0))) / rad;
    const lon = west + x * (east - west);
    pending = true;
    status.textContent = 'Reading native spectrum...';
    try {
      const result = await google.colab.kernel.invokeFunction(endpoint, [lat, lon], {});
      const value = result.data['application/json'];
      status.textContent = value.status;
      plot.hidden = pin.hidden = !value.plot;
      if (value.plot) {
        plot.src = value.plot;
        pin.style.left = 100 * (value.location[1] - west) / (east - west) + '%';
        pin.style.top = 100 * (project(value.location[0]) - y0) / (y1 - y0) + '%';
      }
    } catch (error) {
      status.textContent = 'Could not read the spectrum. Make sure the runtime is connected and run the cell again.';
      plot.hidden = pin.hidden = true;
    } finally {
      pending = false;
    }
  });
})();
"""


def show_emit_l2w_spectrum(l2w, *, wavelength=559, xlim=(400, 900), max_distance_m=130):
    """Show a clickable Rrs spectrum viewer for an ACOLITE EMIT L2W NetCDF.

    The Jupyter widget uses a satellite basemap. Colab uses a clickable
    image without a third-party widget renderer. Both show the same native
    spectrum in sr^-1, and neither interpolates or fills invalid pixels.
    """
    try:
        from google.colab import output
    except ImportError:
        output = None
    params = dict(wavelength=wavelength, xlim=xlim, max_distance_m=max_distance_m)
    if output is not None:
        return colab_rrs_spectrum_map(l2w, **params)
    return rrs_spectrum_map(l2w, **params)
