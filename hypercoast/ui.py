# SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""This module contains the user interface for the hypercoast package."""

import os

import bqplot
import ipyleaflet
import ipywidgets as widgets
import numpy as np
import xarray as xr
from bqplot import pyplot as plt
from ipyfilechooser import FileChooser

from .aviris import extract_aviris
from .common import extract_spectral
from .desis import extract_desis
from .enmap import extract_enmap
from .neon import extract_neon
from .pace import extract_pace
from .prisma import extract_prisma
from .tanager import extract_tanager
from .wyvern import extract_wyvern


def _is_compatible_spectral_axis(spectral_data, axis_key, axis_values, sample_len):
    """Return True if a new spectrum matches the axis already in spectral_data.

    Args:
        spectral_data: Existing mapping stored on ``map._spectral_data``.
        axis_key: Wavelength column key (``"wavelength"``, ``"wavelengths"``,
            or ``None`` for keyless sensors).
        axis_values: Array-like axis values when ``axis_key`` is not ``None``.
        sample_len: Length of the new spectrum array.

    Returns:
        bool: Whether the new spectrum can be stored alongside existing entries.
    """
    if axis_key is not None and len(np.asarray(axis_values)) != sample_len:
        return False
    if not spectral_data:
        return True
    existing_key = next(
        (key for key in ("wavelength", "wavelengths") if key in spectral_data), None
    )
    if existing_key is not None:
        if axis_key != existing_key:
            return False
        return bool(
            np.array_equal(
                np.asarray(spectral_data[existing_key]), np.asarray(axis_values)
            )
        )
    if axis_key is not None:
        return False
    return len(next(iter(spectral_data.values()))) == sample_len


class SpectralWidget(widgets.HBox):
    """
    A widget for spectral data visualization on a map.

    Attributes:
        _host_map (Map): The map to host the widget.
        on_close (function): Function to be called when the widget is closed.
        _output_widget (widgets.Output): The output widget to display results.
        _output_control (ipyleaflet.WidgetControl): The control for the output widget.
        _on_map_interaction (function): Function to handle map interactions.
        _spectral_widget (SpectralWidget): The spectral widget itself.
        _spectral_control (ipyleaflet.WidgetControl): The control for the spectral widget.
    """

    def __init__(
        self, host_map, stack=True, position="topright", xlim=None, ylim=None, **kwargs
    ):
        """
        Initializes a new instance of the SpectralWidget class.

        Args:
            host_map (Map): The map to host the widget.
            stack (bool, optional): Whether to stack the plots. Defaults to True.
            position (str, optional): The position of the widget on the map. Defaults to "topright".
            xlim (tuple, optional): The x-axis limits. Defaults to None.
            ylim (tuple, optional): The y-axis limits. Defaults to None.
        """
        self._host_map = host_map
        self.on_close = None
        self._stack = stack
        self._show_plot = False

        fig_margin = {"top": 20, "bottom": 35, "left": 50, "right": 20}
        fig = plt.figure(
            # title=None,
            fig_margin=fig_margin,
            layout={"width": "500px", "height": "300px"},
        )

        self._fig = fig
        self._host_map._fig = fig

        layer_names = list(host_map.cog_layer_dict.keys())
        layers_widget = widgets.Dropdown(options=layer_names)
        layers_widget.layout.width = "18ex"

        close_btn = widgets.Button(
            icon="times",
            tooltip="Close the widget",
            button_style="primary",
            layout=widgets.Layout(width="32px"),
        )

        reset_btn = widgets.Button(
            icon="trash",
            tooltip="Remove all markers",
            button_style="primary",
            layout=widgets.Layout(width="32px"),
        )

        settings_btn = widgets.Button(
            icon="gear",
            tooltip="Change layer settings",
            button_style="primary",
            layout=widgets.Layout(width="32px"),
        )

        stack_btn = widgets.ToggleButton(
            value=stack,
            icon="area-chart",
            tooltip="Stack spectral signatures",
            button_style="primary",
            layout=widgets.Layout(width="32px"),
        )

        def settings_btn_click(_):
            layer = self._host_map.cog_layer_dict.get(layers_widget.value)
            if (
                layer is None
                or layer.get("hyper") in {"EMIT_L2W", "MSI_L2A"}
                or layer.get("reflectance_overlay")
            ):
                return  # Image overlays do not use the raster layer editor.
            self._host_map._add_layer_editor(
                position="topright",
                layer_dict=self._host_map.cog_layer_dict[layers_widget.value],
            )

        settings_btn.on_click(settings_btn_click)

        def reset_btn_click(_):
            if hasattr(self._host_map, "_plot_marker_cluster"):
                self._host_map._plot_marker_cluster.markers = []
                self._host_map._plot_markers = []

            if hasattr(self._host_map, "_spectral_data"):
                self._host_map._spectral_data = {}

            self._output_widget.clear_output()
            self._show_plot = False
            plt.clear()

        reset_btn.on_click(reset_btn_click)

        save_btn = widgets.Button(
            icon="floppy-o",
            tooltip="Save the data to a CSV",
            button_style="primary",
            layout=widgets.Layout(width="32px"),
        )

        def chooser_callback(chooser):
            if chooser.selected:
                file_path = chooser.selected
                self._host_map.spectral_to_csv(file_path)
                if (
                    hasattr(self._host_map, "_file_chooser_control")
                    and self._host_map._file_chooser_control in self._host_map.controls
                ):
                    self._host_map.remove_control(self._host_map._file_chooser_control)
                    self._host_map._file_chooser.close()

        def save_btn_click(_):
            if not hasattr(self._host_map, "_spectral_data"):
                return

            self._output_widget.clear_output()
            file_chooser = FileChooser(
                os.getcwd(), layout=widgets.Layout(width="454px")
            )
            file_chooser.filter_pattern = "*.csv"
            file_chooser.use_dir_icons = True
            file_chooser.title = "Save spectral data to a CSV file"
            file_chooser.default_filename = "spectral_data.csv"
            file_chooser.show_hidden = False
            file_chooser.register_callback(chooser_callback)
            file_chooser_control = ipyleaflet.WidgetControl(
                widget=file_chooser, position="topright"
            )
            self._host_map.add(file_chooser_control)
            setattr(self._host_map, "_file_chooser", file_chooser)
            setattr(self._host_map, "_file_chooser_control", file_chooser_control)

        save_btn.on_click(save_btn_click)

        def close_widget(_):
            self.cleanup()

        close_btn.on_click(close_widget)

        super().__init__(
            [layers_widget, settings_btn, stack_btn, reset_btn, save_btn, close_btn]
        )

        output = widgets.Output()
        output_control = ipyleaflet.WidgetControl(widget=output, position="bottomright")
        self._output_widget = output
        self._output_control = output_control
        self._host_map.add(output_control)

        if not hasattr(self._host_map, "_spectral_data"):
            self._host_map._spectral_data = {}

        def handle_interaction(**kwargs):

            latlon = kwargs.get("coordinates")
            if latlon is None or layers_widget.value is None:
                return
            lat = latlon[0]
            lon = latlon[1]
            if kwargs.get("type") == "click" and self._host_map._layer_editor is None:
                layer_name = layers_widget.value
                layer = self._host_map.cog_layer_dict[layer_name]
                l2w_hit = None
                msi_values = None
                waves = None
                if layer["hyper"] == "EMIT_L2W":
                    l2w_hit = layer["source"].pick(lat, lon, layer["max_distance_m"])
                    if l2w_hit is None:
                        with self._output_widget:
                            self._output_widget.clear_output()
                            self._show_plot = False
                            print(
                                "No valid Rrs at this pixel. "
                                "Choose a colored water pixel."
                            )
                        return
                    waves = np.asarray(layer["source"].wavelengths)
                    row, col, _ = l2w_hit
                    lat, lon = (
                        float(field[row, col])
                        for field in (layer["source"].lat, layer["source"].lon)
                    )
                    latlon = (lat, lon)

                elif layer["hyper"] == "MSI_L2A":
                    from .msi_l2a import _pick_msi_l2a

                    hit = _pick_msi_l2a(
                        layer["xds"],
                        layer["bands"],
                        lat,
                        lon,
                        grid_transform=layer.get("transform"),
                    )
                    if hit is None:
                        with self._output_widget:
                            self._output_widget.clear_output()
                            self._show_plot = False
                            print(
                                "No valid reflectance here. "
                                "Choose a pixel in the MSI RGB layer."
                            )
                        return
                    waves = layer["wavelengths"]
                    latlon, msi_values = hit
                    lat, lon = latlon

                xlabel = "Wavelength (nm)"
                ylabel = "Reflectance"
                axis_key = None
                axis_values = None
                da = None

                ds = self._host_map.cog_layer_dict[layer_name]["xds"]

                if self._host_map.cog_layer_dict[layer_name]["hyper"] == "XARRAY":
                    da = extract_spectral(ds, lat, lon)
                    xlabel = "Band"
                    ylabel = (
                        "Surface reflectance"
                        if layer.get("reflectance_overlay")
                        else "Value"
                    )
                    if layer.get("reflectance_overlay"):
                        # Validate the axis before storing it; never overwrite
                        # previously collected spectra with another sensor's bands.
                        axis_key = "wavelength"
                        axis_values = layer.get("band_names", da["band"].values)

                elif layer["hyper"] == "EMIT_L2W":
                    _, _, values = l2w_hit
                    da = xr.DataArray(
                        values, dims=["wavelength"], coords={"wavelength": waves}
                    )
                    ylabel = "Rrs (sr⁻¹)"
                    axis_key = "wavelength"
                    axis_values = waves

                elif layer["hyper"] == "MSI_L2A":
                    da = xr.DataArray(
                        msi_values, dims=["wavelength"], coords={"wavelength": waves}
                    )
                    ylabel = "Surface reflectance"
                    axis_key = "wavelength"
                    axis_values = waves

                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "EMIT":
                    da = ds.sel(latitude=lat, longitude=lon, method="nearest")[
                        "reflectance"
                    ]
                    axis_key = "wavelength"
                    axis_values = ds["wavelength"].values

                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "TANAGER":
                    da = extract_tanager(ds, lat, lon)
                    ylabel = "TOA Radiance"
                    axis_key = "wavelength"
                    axis_values = ds["wavelength"].values

                    # da = da.swap_dims({"band": "wavelength"})
                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "PACE":
                    try:
                        da = extract_pace(ds, lat, lon)
                    except Exception:
                        da = xr.DataArray(
                            np.full(len(ds["wavelength"]), np.nan),
                            dims=["wavelength"],
                            coords={"wavelength": ds["wavelength"]},
                        )
                    axis_key = "wavelengths"
                    axis_values = ds["wavelength"].values

                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "DESIS":
                    da = extract_desis(ds, lat, lon)

                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "NEON":
                    da = extract_neon(ds, lat, lon)

                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "AVIRIS":
                    if ds is None:
                        with self._output_widget:
                            print(
                                "AVIRIS spectral extraction requires a local "
                                "reflectance NetCDF dataset. Add the layer again "
                                "with dataset=hypercoast.read_aviris(local_file)."
                            )
                        return
                    try:
                        da = extract_aviris(ds, lat, lon)
                    except (RuntimeError, KeyError) as exc:
                        with self._output_widget:
                            print(exc)
                        return

                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "PRISMA":
                    da = extract_prisma(ds, lat, lon)

                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "EnMAP":
                    da = extract_enmap(ds, lat, lon)

                elif self._host_map.cog_layer_dict[layer_name]["hyper"] == "WYVERN":
                    da = extract_wyvern(ds, lat, lon)

                if da is None:
                    return

                if not _is_compatible_spectral_axis(
                    self._host_map._spectral_data,
                    axis_key,
                    axis_values,
                    len(da.values),
                ):
                    # Spectra share one wavelength column; refuse to store
                    # one on a different axis rather than mislabel it.
                    with self._output_widget:
                        self._output_widget.clear_output()
                        # The figure is gone from the output; show it again
                        # on the next valid click.
                        self._show_plot = False
                        print(
                            "This layer's wavelengths differ from the spectra "
                            "already collected. Click reset to start over."
                        )
                    return

                if axis_key is not None:
                    self._host_map._spectral_data.setdefault(axis_key, axis_values)

                if not hasattr(self._host_map, "_plot_markers"):
                    self._host_map._plot_markers = []
                markers = self._host_map._plot_markers
                marker_cluster = self._host_map._plot_marker_cluster
                markers.append(ipyleaflet.Marker(location=latlon, draggable=False))
                marker_cluster.markers = markers
                self._host_map._plot_marker_cluster = marker_cluster

                sample_key = (
                    f"({lat:.6f} {lon:.6f})"
                    if layer["hyper"] == "MSI_L2A"
                    else f"({lat:.4f} {lon:.4f})"
                )
                self._host_map._spectral_data[sample_key] = da.values

                if self._host_map.cog_layer_dict[layer_name]["hyper"] != "XARRAY":
                    if layer["hyper"] not in {"EMIT_L2W", "MSI_L2A"}:
                        da[da < 0] = np.nan
                    x_axis_options = {"label_offset": "30px"}
                else:
                    x_axis_options = {
                        "label_offset": "30px",
                        "tick_format": "0d",
                        "num_ticks": da.sizes["band"],
                    }
                axes_options = {
                    "x": x_axis_options,
                    "y": {"label_offset": "35px"},
                }

                if layer.get("reflectance_overlay"):
                    plt.figure(key=id(self), fig=self._fig)
                plot_style = {"marker": "circle"} if layer["hyper"] == "MSI_L2A" else {}
                if not stack_btn.value:
                    plt.clear()
                    plt.plot(
                        da.coords[da.dims[0]].values,
                        da.values,
                        axes_options=axes_options,
                        **plot_style,
                    )
                else:
                    color = np.random.rand(
                        3,
                    )
                    if "wavelength" in da.coords:
                        xlabel = "Wavelength (nm)"
                        x_values = da["wavelength"].values
                    else:
                        xlabel = "Band"
                        x_values = da.coords[da.dims[0]].values

                    plt.plot(
                        x_values,
                        da.values,
                        color=color,
                        axes_options=axes_options,
                        **plot_style,
                    )
                    try:
                        if isinstance(self._fig.axes[0], bqplot.ColorAxis):
                            self._fig.axes = self._fig.axes[1:]
                        elif isinstance(self._fig.axes[-1], bqplot.ColorAxis):
                            self._fig.axes = self._fig.axes[:-1]
                    except Exception:
                        pass

                plt.xlabel(xlabel)
                plt.ylabel(ylabel)
                if xlim:
                    plt.xlim(xlim[0], xlim[1])
                if ylim:
                    plt.ylim(ylim[0], ylim[1])

                if not self._show_plot:
                    with self._output_widget:
                        plt.show()
                        self._show_plot = True

                self._host_map.default_style = {"cursor": "crosshair"}

        self._host_map.on_interaction(handle_interaction)
        self._on_map_interaction = handle_interaction

        self._spectral_widget = self
        self._spectral_control = ipyleaflet.WidgetControl(
            widget=self, position=position
        )
        self._host_map.add(self._spectral_control)

    def cleanup(self):
        """Removes the widget from the map and performs cleanup."""
        if self._host_map:
            self._host_map.default_style = {"cursor": "default"}
            self._host_map.on_interaction(self._on_map_interaction, remove=True)

            if self._output_control:
                self._host_map.remove_control(self._output_control)

                if self._output_widget:
                    self._output_widget.close()
                    self._output_widget = None

            if self._spectral_control:
                self._host_map.remove_control(self._spectral_control)
                self._spectral_control = None

                if self._spectral_widget:
                    self._spectral_widget.close()
                    self._spectral_widget = None

            if hasattr(self._host_map, "_plot_marker_cluster"):
                self._host_map._plot_marker_cluster.markers = []
                self._host_map._plot_markers = []

            if hasattr(self._host_map, "_spectral_data"):
                self._host_map._spectral_data = {}

            if hasattr(self, "_output_widget") and self._output_widget is not None:
                self._output_widget.clear_output()

        if self.on_close is not None:
            self.on_close()
