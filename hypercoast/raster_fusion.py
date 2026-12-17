"""Windowed, model-agnostic fusion of two aligned reflectance rasters."""

import math
import os
import shutil
import uuid
from pathlib import Path
from typing import Callable

import numpy as np


def _grid_ratio(low, high):
    """Validate that two rasters share a grid and return their resolution ratio.

    Args:
        low: Open rasterio dataset for the low-resolution input.
        high: Open rasterio dataset for the high-resolution guidance input.

    Returns:
        The integer ratio between the low and high pixel sizes (at least 2).

    Raises:
        ValueError: If the CRS, grid orientation, dtypes, bounds or ratio do
            not match the requirements of ``fuse_aligned_rasters``.
    """
    if low.crs is None or not low.crs.is_projected or low.crs != high.crs:
        raise ValueError("Inputs must have the same projected CRS.")
    for raster in (low, high):
        t = raster.transform
        if (
            not all(math.isfinite(v) for v in tuple(t)[:6])
            or t.b != 0
            or t.d != 0
            or t.a <= 0
            or t.e >= 0
        ):
            raise ValueError(
                "Inputs must use north-up grids without rotation or shear."
            )
        if not all(np.dtype(v).kind == "f" for v in raster.dtypes):
            raise ValueError("Inputs must contain floating-point reflectance bands.")
    lt, ht = low.transform, high.transform
    ratio = round(lt.a / ht.a)
    tol = min(ht.a, -ht.e) * 1e-6
    if (
        ratio < 2
        or high.width != low.width * ratio
        or high.height != low.height * ratio
        or not math.isclose(lt.a, ht.a * ratio, rel_tol=1e-10, abs_tol=tol)
        or not math.isclose(lt.e, ht.e * ratio, rel_tol=1e-10, abs_tol=tol)
        or any(abs(a - b) > tol for a, b in zip(low.bounds, high.bounds))
    ):
        raise ValueError(
            "Inputs must share bounds and have the same integer resolution ratio "
            "in both axes (at least 2)."
        )
    return ratio


def _read_tile(source, row, col, size, window_type):
    """Read an in-bounds, mask-aware intersection into a fixed NaN-padded tile.

    Args:
        source: Open rasterio dataset to read from.
        row: Top row of the tile in source pixels; may be negative.
        col: Left column of the tile in source pixels; may be negative.
        size: Side length of the square tile in source pixels.
        window_type: The ``rasterio.windows.Window`` class.

    Returns:
        A float32 array of shape ``(source.count, size, size)`` with NaN for
        masked, non-finite and out-of-bounds pixels.
    """
    t = np.full((source.count, size, size), np.nan, dtype=np.float32)
    top, left = max(row, 0), max(col, 0)
    bottom, right = min(row + size, source.height), min(col + size, source.width)
    data = source.read(
        window=window_type(left, top, right - left, bottom - top),
        masked=True,
        out_dtype="float32",
    ).filled(np.nan)
    data[~np.isfinite(data)] = np.nan
    t[:, top - row : bottom - row, left - col : right - col] = data
    return t


def _copy_no_clobber(src, dst):
    """Copy a file to a new path, failing if the destination exists.

    Args:
        src: Path of the completed file to copy.
        dst: Destination path; it is created exclusively.

    Raises:
        FileExistsError: If ``dst`` already exists.
    """
    with open(dst, "xb") as out:
        try:
            with open(src, "rb") as inp:
                shutil.copyfileobj(inp, out)
        except BaseException:
            out.close()
            Path(dst).unlink(missing_ok=True)
            raise


def fuse_aligned_rasters(
    low_res_path: str | Path,
    high_res_path: str | Path,
    out_path: str | Path,
    predictor: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    tile_size: int = 96,
    halo: int = 0,
    overwrite: bool = False,
) -> Path:
    """Fuse two exactly aligned rasters in windows without loading whole scenes.

    Inputs must have float bands, the same projected CRS and bounds, and
    north-up grids; the high grid must be an integer multiple (at least 2)
    of the low grid in both dimensions. This function does not reproject,
    normalize, or interpret bands. The caller supplies those decisions.
    This function requires the optional rasterio dependency from the legacy extra.

    Args:
        low_res_path: Input raster whose bands are reconstructed.
        high_res_path: Higher-resolution guidance raster.
        out_path: Output float32 GeoTIFF path. Its parent must exist.
        predictor: Callable accepting two channel-first float32 NumPy arrays
            (low then high resolution), including NaNs for missing data and
            outside-grid padding. Returns a floating-point NumPy array with
            the low input's band count and the high input's spatial shape.
        tile_size: Core tile size in low-resolution pixels.
        halo: Additional context on each side in low-resolution pixels.
            Padded edges and halo are discarded on write; no blending is used.
        overwrite: Replace an existing output only after successful fusion.
            Existing GDAL sidecars (``.msk``, ``.aux.xml``, ``.ovr``) next to
            the output are never replaced, since they would describe the old
            raster; remove them first.

    Returns:
        Path to the completed raster on the guidance grid, with the low input's
        band descriptions and per-band metadata. Missing input support in any
        low or guidance band is written as NaN in all output bands; predictor
        NaN or infinite values are written as NaN. Fully invalid cores are
        skipped. Callback arrays have the same padded shape for every tile.

    Raises:
        ValueError: If an argument or the input grids are invalid, the output
            path names an input, or the predictor returns a bad array.
        TypeError: If ``predictor`` is not callable.
        ImportError: If rasterio is not installed.
        FileExistsError: If the output exists and ``overwrite`` is False, or
            GDAL sidecars for the output already exist.
    """
    for name, value, minimum in (("tile_size", tile_size, 1), ("halo", halo, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
        if value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    tile_size, halo = int(tile_size), int(halo)
    if not callable(predictor):
        raise TypeError("predictor must be callable.")
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError as exc:
        raise ImportError(
            "fuse_aligned_rasters requires rasterio; install hypercoast[legacy]."
        ) from exc
    low_res_path, high_res_path, out_path = map(
        Path, (low_res_path, high_res_path, out_path)
    )
    if out_path.resolve() in (low_res_path.resolve(), high_res_path.resolve()):
        raise ValueError("Output must not replace either input.")
    if out_path.exists() and not overwrite:
        raise FileExistsError(out_path)

    sidecars = (".msk", ".aux.xml", ".ovr")
    if any(Path(f"{out_path}{suffix}").exists() for suffix in sidecars):
        raise FileExistsError(
            "Output has existing GDAL sidecars; choose a different output path."
        )

    tmp = None
    try:
        with rasterio.open(low_res_path) as low, rasterio.open(high_res_path) as high:
            ratio = _grid_ratio(low, high)
            # rasterio creates this file itself, so it gets the umask-based
            # mode of a direct write rather than a private temp-file mode.
            tmp = out_path.parent / f".{out_path.name}.{uuid.uuid4().hex}.tmp.tif"
            padded = tile_size + 2 * halo
            step = tile_size * ratio
            # Largest TIFF block size (a multiple of 16) dividing the write
            # step, so each window covers whole compressed blocks.
            block = next((b for b in (256, 128, 64, 32, 16) if step % b == 0), 256)
            border = halo * ratio
            with rasterio.open(
                tmp,
                "w",
                driver="GTiff",
                width=high.width,
                height=high.height,
                count=low.count,
                crs=high.crs,
                transform=high.transform,
                dtype="float32",
                nodata=np.nan,
                tiled=True,
                blockxsize=block,
                blockysize=block,
                compress="deflate",
                BIGTIFF="IF_SAFER",
            ) as target:
                for band, desc in enumerate(low.descriptions, 1):
                    if desc:
                        target.set_band_description(band, desc)
                    if low.units[band - 1]:
                        target.set_band_unit(band, low.units[band - 1])
                    # Source statistics are not valid for predicted pixels.
                    tags = {
                        k: v
                        for k, v in low.tags(band).items()
                        if not k.startswith("STATISTICS_")
                    }
                    if tags:
                        target.update_tags(band, **tags)
                for row in range(0, low.height, tile_size):
                    for col in range(0, low.width, tile_size):
                        h = min(tile_size, low.height - row)
                        w = min(tile_size, low.width - col)
                        low_tile = _read_tile(
                            low, row - halo, col - halo, padded, Window
                        )
                        high_tile = _read_tile(
                            high,
                            (row - halo) * ratio,
                            (col - halo) * ratio,
                            padded * ratio,
                            Window,
                        )
                        crop = (
                            slice(border, border + h * ratio),
                            slice(border, border + w * ratio),
                        )
                        coverage = np.isfinite(
                            low_tile[:, halo : halo + h, halo : halo + w]
                        ).all(axis=0)
                        coverage = np.repeat(
                            np.repeat(coverage, ratio, axis=0), ratio, axis=1
                        )
                        coverage &= np.isfinite(high_tile[(slice(None), *crop)]).all(
                            axis=0
                        )
                        shape = (low.count, padded * ratio, padded * ratio)
                        core = np.full(
                            (low.count, h * ratio, w * ratio), np.nan, dtype=np.float32
                        )
                        if coverage.any():
                            pred = predictor(low_tile, high_tile)
                            if (
                                not isinstance(pred, np.ndarray)
                                or np.ma.isMaskedArray(pred)
                                or pred.shape != shape
                                or pred.dtype.kind != "f"
                            ):
                                raise ValueError(
                                    "predictor must return a floating-point NumPy "
                                    f"array of shape {shape}."
                                )
                            core[:] = pred[(slice(None), *crop)]
                            core[:, ~coverage] = np.nan
                            core[~np.isfinite(core)] = np.nan
                        target.write(
                            core,
                            window=Window(
                                col * ratio, row * ratio, w * ratio, h * ratio
                            ),
                        )
        if overwrite:
            os.replace(tmp, out_path)
        else:
            try:
                # Atomic no-clobber publication on the same filesystem.
                os.link(tmp, out_path)
            except FileExistsError:
                # A subclass of OSError: keep it out of the fallback below.
                raise
            except OSError:
                # No hard links (FAT, some network mounts): exclusive create
                # still refuses to replace a file created in the meantime.
                _copy_no_clobber(tmp, out_path)
        return out_path
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
