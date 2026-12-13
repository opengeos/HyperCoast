# SPDX-FileCopyrightText: 2026 Bingqing Liu
#
# SPDX-License-Identifier: MIT

"""Pixel classification from georeferenced, explicitly labeled raster cells."""

from pathlib import Path

import numpy as np


def _is_int(value):
    """Return whether a value is a Python or NumPy integer, excluding booleans.

    Args:
        value: The value to check.

    Returns:
        True for integers, False otherwise.
    """
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _read_aligned(rasterio, path, reference):
    """Read a single-band raster only if its complete grid matches."""
    with rasterio.open(path) as src:
        if (
            src.count != 1
            or src.crs != reference.crs
            or src.shape != reference.shape
            or src.transform != reference.transform
        ):
            raise ValueError(f"{path} must be a single-band raster on the image grid.")
        return src.read(1, masked=True)


def train_benthic_labels(
    image,
    labels,
    output,
    *,
    class_map=None,
    valid_mask=None,
    groups=None,
    classifier="random_forest",
    sample_cap=10000,
    random_state=42,
):
    """Train a tree classifier from labeled pixels and save a candidate GeoTIFF.

    Only explicitly labeled, valid pixels are used for training. Input label
    nodata is mandatory and never enters training. This function does not
    modify the reference image, label raster, or mask. Rasters are read with
    rasterio directly rather than through ``hypercoast.io_backend``, because
    the inputs are generic GeoTIFFs rather than sensor products.

    Args:
        image: Georeferenced multi-band feature GeoTIFF.
        labels: Single-band integer label raster on the same grid, with nodata.
        output: New output GeoTIFF path. Class codes are 0–254, with 255 nodata.
        class_map: Optional mapping of input label codes to output class codes.
            When supplied, only input classes in this mapping are used.
        valid_mask: Optional aligned raster with 1 for usable pixels.
        groups: Optional aligned positive integer polygon/block IDs. When
            supplied, only positive group IDs contribute training samples.
            Reuse an ID across polygons that should be held out together.
        classifier: "random_forest", "extra_trees", or "auto". Auto compares
            both on the same group folds and otherwise falls back to RF.
        sample_cap: Maximum training pixels per class, sampled before fitting.
        random_state: Reproducible sampling and model seed.

    Returns:
        A dictionary with the fitted model, output path, per-class sample
        counts, and any group validation scores. Group scores are internal
        diagnostics, not independent field validation.
    """
    try:
        import rasterio  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError as exc:
        raise ImportError("Training requires rasterio and scikit-learn.") from exc

    if classifier not in {"auto", "random_forest", "extra_trees"}:
        raise ValueError("Choose auto, random_forest, or extra_trees.")
    if not _is_int(sample_cap) or sample_cap < 2:
        raise ValueError("sample_cap must be an integer of at least 2.")
    sample_cap = int(sample_cap)
    if class_map is not None:
        if not class_map or any(
            not _is_int(k) or not _is_int(v) or not 0 <= v < 255
            for k, v in class_map.items()
        ):
            raise ValueError("class_map must map integer labels to codes 0–254.")
        class_map = {int(k): int(v) for k, v in class_map.items()}

    output = Path(output)
    # Reserve the output path atomically so a concurrent call cannot claim it.
    with open(output, "x"):
        pass
    try:
        return _train(
            image,
            labels,
            output,
            class_map,
            valid_mask,
            groups,
            classifier,
            sample_cap,
            random_state,
        )
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def _train(
    image,
    labels,
    output,
    class_map,
    valid_mask,
    groups,
    classifier,
    sample_cap,
    random_state,
):
    """Fit the classifier and write predictions to a reserved output path.

    Args:
        image: Georeferenced multi-band feature GeoTIFF.
        labels: Single-band integer label raster on the image grid.
        output: Output GeoTIFF path, already reserved by the caller.
        class_map: Validated mapping of input codes to output codes, or None.
        valid_mask: Optional aligned raster with 1 for usable pixels.
        groups: Optional aligned positive integer polygon/block IDs.
        classifier: "random_forest", "extra_trees", or "auto".
        sample_cap: Maximum training pixels per class.
        random_state: Reproducible sampling and model seed.

    Returns:
        The result dictionary described in ``train_benthic_labels``.
    """
    import rasterio
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold

    with rasterio.open(image) as src:
        if src.crs is None:
            raise ValueError("The image must have a CRS.")
        if src.count * src.width * src.height > 100_000_000:
            raise ValueError("Feature stack is too large; use a smaller GeoTIFF.")
        raw = _read_aligned(rasterio, labels, src)
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("Use an integer label raster with explicit nodata.")
        with rasterio.open(labels) as label_src:
            label_nodata = label_src.nodata
            if label_nodata is None:
                raise ValueError("The label raster must declare its nodata value.")
        group_ids = None if groups is None else _read_aligned(rasterio, groups, src)
        if group_ids is not None and not np.issubdtype(group_ids.dtype, np.integer):
            raise ValueError("Use integer polygon or block IDs for groups.")
        cube = src.read(masked=True, out_dtype="float32").filled(np.nan)
        features = cube.reshape(src.count, -1).T
        valid = np.isfinite(features).all(axis=1)
        if valid_mask is not None:
            valid &= _read_aligned(rasterio, valid_mask, src).filled(0).ravel() == 1
        profile = dict(
            driver="GTiff",
            dtype="uint8",
            count=1,
            nodata=255,
            width=src.width,
            height=src.height,
            crs=src.crs,
            transform=src.transform,
            compress="deflate",
        )
        shape = src.shape

    observed = valid & ~np.ma.getmaskarray(raw).ravel()
    if group_ids is not None:
        group_ids = group_ids.filled(0).ravel()
        observed &= group_ids > 0
    raw = raw.data.ravel()
    # An internal mask can override nodata masking, so exclude nodata explicitly.
    observed &= raw != label_nodata
    mapping = (
        class_map
        if class_map is not None
        else {int(code): int(code) for code in np.unique(raw[observed])}
    )
    if any(not 0 <= code < 255 for code in mapping.values()):
        raise ValueError("Use label codes 0–254 or remap them with class_map.")
    target = np.full(len(raw), 255, dtype="uint8")
    for old, new in mapping.items():
        target[observed & (raw == old)] = new
    rng = np.random.default_rng(random_state)
    classes = np.unique(target[target != 255])
    if len(classes) < 2:
        raise ValueError("Need valid labeled pixels from at least two classes.")
    sample = []
    for code in classes:
        idx = np.flatnonzero(target == code)
        sample.append(
            rng.choice(idx, sample_cap, replace=False) if idx.size > sample_cap else idx
        )
    indices = np.concatenate(sample)
    x, y = features[indices], target[indices]
    factories = {
        "random_forest": RandomForestClassifier,
        "extra_trees": ExtraTreesClassifier,
    }

    def build(name):
        """Build a fresh estimator so folds do not share fitted state."""
        return factories[name](
            n_estimators=140,
            min_samples_leaf=6,
            class_weight="balanced",
            random_state=random_state,
        )

    scores = {}
    if classifier == "auto":
        classifier = "random_forest"
        if group_ids is not None:
            g = group_ids[indices]
            n = min(3, *(len(np.unique(g[y == code])) for code in classes))
            if n >= 2:
                cv = StratifiedGroupKFold(
                    n_splits=n, shuffle=True, random_state=random_state
                )
                folds = [
                    (train_idx, test_idx)
                    for train_idx, test_idx in cv.split(x, y, g)
                    if np.array_equal(np.unique(y[train_idx]), classes)
                    and np.array_equal(np.unique(y[test_idx]), classes)
                ]
                if len(folds) >= 2:
                    scores = {
                        name: float(
                            np.mean(
                                [
                                    balanced_accuracy_score(
                                        y[test_idx],
                                        build(name)
                                        .fit(x[train_idx], y[train_idx])
                                        .predict(x[test_idx]),
                                    )
                                    for train_idx, test_idx in folds
                                ]
                            )
                        )
                        for name in factories
                    }
                    classifier = max(scores, key=scores.get)
    model = build(classifier).fit(x, y)
    predicted = np.full(len(raw), 255, dtype="uint8")
    valid_indices = np.flatnonzero(valid)
    for offset in range(0, len(valid_indices), 100_000):
        batch = valid_indices[offset : offset + 100_000]
        predicted[batch] = model.predict(features[batch])
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(predicted.reshape(shape), 1)
        dst.update_tags(meaning="Model predictions; not independent reference labels")
    return {
        "model": model,
        "path": output,
        "classifier": classifier,
        "training_pixels": {int(code): len(ix) for code, ix in zip(classes, sample)},
        "group_scores": scores,
    }
