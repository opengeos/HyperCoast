# Changelog

## v0.30.0 - Current

**What's Changed**

-   Run PACE water-quality inference natively with versioned models in [#320](https://github.com/opengeos/HyperCoast/pull/320).
-   Add native Sentinel-2 MSI water-quality predictions in [#321](https://github.com/opengeos/HyperCoast/pull/321).
-   Add Sentinel-2 MSI L2W spectra and interactive Rrs maps, and clarify the scene modes in [#322](https://github.com/opengeos/HyperCoast/pull/322) and [#324](https://github.com/opengeos/HyperCoast/pull/324).
-   Add Sentinel-2 MSI Level-2A SAFE download in [#329](https://github.com/opengeos/HyperCoast/pull/329).
-   Read native Sentinel-2 MSI Level-2A SAFE reflectance with both I/O backends in [#331](https://github.com/opengeos/HyperCoast/pull/331) and [#333](https://github.com/opengeos/HyperCoast/pull/333).
-   Add eight-band PlanetScope surface reflectance downloads in [#334](https://github.com/opengeos/HyperCoast/pull/334).
-   Add a native-grid eight-band PlanetScope surface reflectance reader with both I/O backends in [#335](https://github.com/opengeos/HyperCoast/pull/335) and [#338](https://github.com/opengeos/HyperCoast/pull/338).
-   Search overlapping EMIT and Sentinel-2 acquisitions in [#350](https://github.com/opengeos/HyperCoast/pull/350).
-   Add windowed fusion for aligned reflectance rasters in [#349](https://github.com/opengeos/HyperCoast/pull/349).
-   Add RGB previews, aligned comparisons, and a Sentinel-2 MSI Level-2A map layer in [#352](https://github.com/opengeos/HyperCoast/pull/352).
-   Add geographic plotting for EMIT water-quality retrievals, keeping cells next to missing geolocation in [#347](https://github.com/opengeos/HyperCoast/pull/347) and [#348](https://github.com/opengeos/HyperCoast/pull/348).
-   Add a local GeoTIFF polygon annotation editor and preserve source product names in its exports in [#327](https://github.com/opengeos/HyperCoast/pull/327) and [#330](https://github.com/opengeos/HyperCoast/pull/330).
-   Add sensor-neutral supervised benthic label training in [#328](https://github.com/opengeos/HyperCoast/pull/328).
-   Add Pyodide compatibility and JupyterLite support, covering nine sensors in [#318](https://github.com/opengeos/HyperCoast/pull/318) and [#326](https://github.com/opengeos/HyperCoast/pull/326).
-   Add an interactive WebAssembly hyperspectral Playground page to the docs, with loading feedback and a map fullscreen button in [#319](https://github.com/opengeos/HyperCoast/pull/319), [#323](https://github.com/opengeos/HyperCoast/pull/323), and [#325](https://github.com/opengeos/HyperCoast/pull/325).
-   Raise the minimum versions of ipywidgets to 8.1.9 and anywidget to 0.11.0 in [#342](https://github.com/opengeos/HyperCoast/pull/342) and [#343](https://github.com/opengeos/HyperCoast/pull/343).

**Full Changelog**: [v0.29.0...v0.30.0](https://github.com/opengeos/HyperCoast/compare/v0.29.0...v0.30.0)

## v0.29.0 - Dec 10, 2026

**What's Changed**

-   Add a PACE OCI Level-2 surface reflectance downloader in [#305](https://github.com/opengeos/HyperCoast/pull/305).
-   Add PACE-OCI water-quality prediction functions in [#306](https://github.com/opengeos/HyperCoast/pull/306).
-   Add Sentinel-2 MSI download by scene name in [#307](https://github.com/opengeos/HyperCoast/pull/307).
-   Run EMIT water-quality inference natively with versioned, checksum-verified models via the `hypercoast[ml]` extra in [#308](https://github.com/opengeos/HyperCoast/pull/308).
-   Add an optional EMIT L2W workflow to `run_acolite` in [#309](https://github.com/opengeos/HyperCoast/pull/309).
-   Add an ACOLITE EMIT L2W Rrs reader (`read_emit_l2w`) that supports both I/O backends in [#311](https://github.com/opengeos/HyperCoast/pull/311).
-   Support ACOLITE EMIT L2W in HyperCoast spectral maps in [#312](https://github.com/opengeos/HyperCoast/pull/312).
-   Plot PACE water-quality retrievals over a same-overpass SFREFL true-color image in [#314](https://github.com/opengeos/HyperCoast/pull/314).
-   Add optional native-grid land and water masking in [#315](https://github.com/opengeos/HyperCoast/pull/315).
-   Fix the QGIS Spectral Plot reporting matplotlib missing when QGIS preloads matplotlib in [#313](https://github.com/opengeos/HyperCoast/pull/313).
-   Add AGENTS.md and test on Python 3.11 to 3.14, defaulting to 3.13, in [#310](https://github.com/opengeos/HyperCoast/pull/310).

**Full Changelog**: [v0.28.1...v0.29.0](https://github.com/opengeos/HyperCoast/compare/v0.28.1...v0.29.0)

## v0.28.1 - Dec 07, 2026

**What's Changed**

-   Add EMIT water-quality prediction functions in [#300](https://github.com/opengeos/HyperCoast/pull/300).
-   Switch the documentation site from MkDocs to Zensical in [#301](https://github.com/opengeos/HyperCoast/pull/301).
-   Use notebook filenames for the Examples and Workshops menus in [#302](https://github.com/opengeos/HyperCoast/pull/302).
-   Add a Claude code review workflow in [#299](https://github.com/opengeos/HyperCoast/pull/299).

**Full Changelog**: [v0.28.0...v0.28.1](https://github.com/opengeos/HyperCoast/compare/v0.28.0...v0.28.1)

## v0.28.0 - Dec 01, 2026

**What's Changed**

-   Adopt `terrio>=0.11.0` as the default pure-Rust hyperspectral I/O backend across all sensors and the QGIS plugin, with opt-in legacy support via `HyperCoast[legacy]` in [#297](https://github.com/opengeos/HyperCoast/pull/297).
-   Add `terrio` example notebooks covering pure-Rust I/O and lazy remote HTTPS streaming.
-   Make the QGIS plugin registry-driven to support all HyperCoast hyperspectral formats in [#289](https://github.com/opengeos/HyperCoast/pull/289).
-   Fix QGIS plugin tests under pytest 9.2 and drop Netlify preview workflow in [#293](https://github.com/opengeos/HyperCoast/pull/293).

**Full Changelog**: [v0.27.0...v0.28.0](https://github.com/opengeos/HyperCoast/compare/v0.27.0...v0.28.0)

## v0.27.0 - May 29, 2026

**What's Changed**

-   Add Python 3.11 as the minimum supported Python version.
-   Add CLI and sensor registry foundations for shared search, image, extraction, and processing workflows.
-   Expand CI coverage to run the package test suite in the Linux workflow.
-   Refresh API navigation and QGIS plugin packaging documentation.

## v0.7.6 - Aug 07, 2024

**What's Changed**

-   [pre-commit.ci] pre-commit autoupdate by @pre-commit-ci in [#107](https://github.com/opengeos/HyperCoast/pull/107)
-   Clean up file path in notebook by @giswqs in [#108](https://github.com/opengeos/HyperCoast/pull/108)
-   Fix read_pace bug for V2 by @giswqs in [#109](https://github.com/opengeos/HyperCoast/pull/109)

**Full Changelog**: [v0.7.5...v0.7.6](https://github.com/opengeos/HyperCoast/compare/v0.7.5...v0.7.6)

## v0.7.5 - Aug 05, 2024

**What's Changed**

-   ci(Mergify): configuration update by @slowy07 in [#99](https://github.com/opengeos/HyperCoast/pull/99)
-   Add support for PCA by @giswqs in [#100](https://github.com/opengeos/HyperCoast/pull/100)
-   Update mergify by @giswqs in [#101](https://github.com/opengeos/HyperCoast/pull/101)
-   Add support for displaying field data by @giswqs in [#106](https://github.com/opengeos/HyperCoast/pull/106)

**Full Changelog**: [v0.7.4...v0.7.5](https://github.com/opengeos/HyperCoast/compare/v0.7.4...v0.7.5)

## v0.7.4 - Aug 01, 2024

**What's Changed**

-   Remove AVIRIS image bounds by @giswqs in [#96](https://github.com/opengeos/HyperCoast/pull/96)
-   Fix read_pace bug for V2 by @giswqs in [#97](https://github.com/opengeos/HyperCoast/pull/97)

**Full Changelog**: [v0.7.3...v0.7.4](https://github.com/opengeos/HyperCoast/compare/v0.7.3...v0.7.4)

## v0.7.3 - Jul 30, 2024

**What's Changed**

-   Add reuse license management framework by @giswqs in [#83](https://github.com/opengeos/HyperCoast/pull/83)
-   Add reuse dep and file header by @giswqs in [#84](https://github.com/opengeos/HyperCoast/pull/84)
-   Pin reuse version by @giswqs in [#85](https://github.com/opengeos/HyperCoast/pull/85)
-   Decapitalize Pringle et al title by @giswqs in [#89](https://github.com/opengeos/HyperCoast/pull/89)
-   Remove sentence and citations by @giswqs in [#90](https://github.com/opengeos/HyperCoast/pull/90)
-   Explain hyperspectral and other jargon by @giswqs in [#91](https://github.com/opengeos/HyperCoast/pull/91)
-   Add xlim parameter for the spectral widget by @giswqs in [#93](https://github.com/opengeos/HyperCoast/pull/93)

**Full Changelog**: [v0.7.2...v0.7.3](https://github.com/opengeos/HyperCoast/compare/v0.7.2...v0.7.3)

## v0.7.2 - Jul 23, 2024

**What's Changed**

-   Update paper by @bingqing-liu in [#74](https://github.com/opengeos/HyperCoast/pull/74)
-   Update pyvista dependencies by @giswqs in [#75](https://github.com/opengeos/HyperCoast/pull/75)
-   chore: improving testing and typehinting by @slowy07 in [#77](https://github.com/opengeos/HyperCoast/pull/77)
-   Add support for generic dataset by @giswqs in [#78](https://github.com/opengeos/HyperCoast/pull/78)
-   Clarify license info by @giswqs in [#79](https://github.com/opengeos/HyperCoast/pull/79)
-   Add multispectral notebook example by @giswqs in [#80](https://github.com/opengeos/HyperCoast/pull/80)
-   Add support for acolite by @giswqs in [#81](https://github.com/opengeos/HyperCoast/pull/81)

**New Contributors**

-   @slowy07 made their first contribution in [#77](https://github.com/opengeos/HyperCoast/pull/77)

**Full Changelog**: [v0.7.0...v0.7.2](https://github.com/opengeos/HyperCoast/compare/v0.7.0...v0.7.2)

## v0.7.1 - Jul 20, 2024

**What's Changed**

-   Update paper by @bingqing-liu in [#74](https://github.com/opengeos/HyperCoast/pull/74)
-   Update pyvista dependencies by @giswqs in [#75](https://github.com/opengeos/HyperCoast/pull/75)
-   chore: improving testing and typehinting by @slowy07 in [#77](https://github.com/opengeos/HyperCoast/pull/77)
-   Add support for generic dataset by @giswqs in [#78](https://github.com/opengeos/HyperCoast/pull/78)
-   Clarify license info by @giswqs in [#79](https://github.com/opengeos/HyperCoast/pull/79)

**New Contributors**

-   @slowy07 made their first contribution in [#77](https://github.com/opengeos/HyperCoast/pull/77)

**Full Changelog**: [v0.7.0...v0.7.1](https://github.com/opengeos/HyperCoast/compare/v0.7.0...v0.7.1)

## v0.7.0 - Jul 08, 2024

**What's Changed**

-   Improve the pace chla function by @giswqs in [#70](https://github.com/opengeos/HyperCoast/pull/70)
-   Add JOSS paper draft by @giswqs in [#71](https://github.com/opengeos/HyperCoast/pull/71)
-   Add unittests by @giswqs in [#72](https://github.com/opengeos/HyperCoast/pull/72)
-   Add EMIT workshop notebook by @giswqs in [#73](https://github.com/opengeos/HyperCoast/pull/73)

**Full Changelog**: [v0.6.3...v0.7.0](https://github.com/opengeos/HyperCoast/compare/v0.6.3...v0.7.0)

## v0.6.3 - Jul 01, 2024

**What's Changed**

-   Update pace_chla_to_image_function by @giswqs in [#69](https://github.com/opengeos/HyperCoast/pull/69)

**Full Changelog**: [v0.6.2...v0.6.3](https://github.com/opengeos/HyperCoast/compare/v0.6.2...v0.6.3)

## v0.6.2 - Jun 30, 2024

**What's Changed**

-   Add search_datasets function and improve notebook example by @giswqs in [#66](https://github.com/opengeos/HyperCoast/pull/66)
-   Add PACE OCI Level-1 notebook example by @giswqs in [#67](https://github.com/opengeos/HyperCoast/pull/67)
-   Add PACE pixel location function by @giswqs in [#68](https://github.com/opengeos/HyperCoast/pull/68)

**Full Changelog**: [v0.6.1...v0.6.2](https://github.com/opengeos/HyperCoast/compare/v0.6.1...v0.6.2)

## v0.6.1 - Jun 30, 2024

**What's Changed**

-   Add more demos to docs by @giswqs in [#63](https://github.com/opengeos/HyperCoast/pull/63)
-   Fix typos by @giswqs in [#64](https://github.com/opengeos/HyperCoast/pull/64)
-   Add support for reading PACE OCI L2 data by @giswqs in [#65](https://github.com/opengeos/HyperCoast/pull/65)

**Full Changelog**: [v0.6.0...v0.6.1](https://github.com/opengeos/HyperCoast/compare/v0.6.0...v0.6.1)

## v0.6.0 - Jun 26, 2024

**What's Changed**

-   Add support for PACE Chlorophyll data by @giswqs in [#62](https://github.com/opengeos/HyperCoast/pull/62)

**Full Changelog**: [v0.5.5...v0.6.0](https://github.com/opengeos/HyperCoast/compare/v0.5.5...v0.6.0)

## v0.5.5 - Jun 25, 2024

**What's Changed**

-   Add image slicing demos to docs by @giswqs in [#56](https://github.com/opengeos/HyperCoast/pull/56)
-   Add dependabot by @giswqs in [#58](https://github.com/opengeos/HyperCoast/pull/58)
-   Bump nwtgck/actions-netlify from 2.0 to 3.0 by @dependabot in [#59](https://github.com/opengeos/HyperCoast/pull/59)
-   Bump conda-incubator/setup-miniconda from 2 to 3 by @dependabot in [#60](https://github.com/opengeos/HyperCoast/pull/60)
-   Add ERA5 temperature data notebook by @giswqs in [#61](https://github.com/opengeos/HyperCoast/pull/61)

**New Contributors**

-   @dependabot made their first contribution in [#59](https://github.com/opengeos/HyperCoast/pull/59)

**Full Changelog**: [v0.5.4...v0.5.5](https://github.com/opengeos/HyperCoast/compare/v0.5.4...v0.5.5)

## v0.5.4 - Jun 14, 2024

**What's Changed**

-   Add support for interactive slicing by @giswqs in [#54](https://github.com/opengeos/HyperCoast/pull/54)
-   Add image slicing notebook example by @giswqs in [#55](https://github.com/opengeos/HyperCoast/pull/55)

**Full Changelog**: [v0.5.3...v0.5.4](https://github.com/opengeos/HyperCoast/compare/v0.5.3...v0.5.4)

## v0.5.3 - Jun 12, 2024

**What's Changed**

-   Add EMIT image cube example by @giswqs in [#51](https://github.com/opengeos/HyperCoast/pull/51)
-   Refactor read_neon() function to support generalized NEON data reading by @gponce-ars in [#52](https://github.com/opengeos/HyperCoast/pull/52)

**New Contributors**

-   @gponce-ars made their first contribution in [#52](https://github.com/opengeos/HyperCoast/pull/52)

**Full Changelog**: [v0.5.2...v0.5.3](https://github.com/opengeos/HyperCoast/compare/v0.5.2...v0.5.3)

## v0.5.2 - Jun 11, 2024

**What's Changed**

-   Fix RGB image reshape bug for image cube by @giswqs in [#49](https://github.com/opengeos/HyperCoast/pull/49)

**Full Changelog**: [v0.5.1...v0.5.2](https://github.com/opengeos/HyperCoast/compare/v0.5.1...v0.5.2)

## v0.5.1 - Jun 11, 2024

**What's Changed**

-   Add support for 3D visualization by @giswqs in [#47](https://github.com/opengeos/HyperCoast/pull/47)
-   Add image cube demo to docs by @giswqs in [#48](https://github.com/opengeos/HyperCoast/pull/48)

**Full Changelog**: [v0.5.0...v0.5.1](https://github.com/opengeos/HyperCoast/compare/v0.5.0...v0.5.1)

## v0.5.0 - Jun 10, 2024

**What's Changed**

-   Add support for NEON AOP data by @giswqs in [#43](https://github.com/opengeos/HyperCoast/pull/43)
-   Add support for AVIRIS data by @giswqs in [#44](https://github.com/opengeos/HyperCoast/pull/44)
-   Add support for changing band combinations and colormaps interactively by @giswqs in [#46](https://github.com/opengeos/HyperCoast/pull/46)

**Full Changelog**: [v0.4.0...v0.5.0](https://github.com/opengeos/HyperCoast/compare/v0.4.0...v0.5.0)

## v0.4.0 - Jun 03, 2024

**What's Changed**

-   Add support for searching and downloading ECOSTRESS data by @giswqs in [#37](https://github.com/opengeos/HyperCoast/pull/37)
-   Add support for visualizing DESIS hyperspectral data by @giswqs in [#38](https://github.com/opengeos/HyperCoast/pull/38)

**Full Changelog**: [v0.3.3...v0.4.0](https://github.com/opengeos/HyperCoast/compare/v0.3.3...v0.4.0)

## v0.3.3 - May 19, 2024

**What's Changed**

-   Add functions for searching PACE and EMIT data by @giswqs in [#34](https://github.com/opengeos/HyperCoast/pull/34)
-   Add stacking for spectral signatures by @giswqs in [#35](https://github.com/opengeos/HyperCoast/pull/35)

**Full Changelog**: [v0.3.2...v0.3.3](https://github.com/opengeos/HyperCoast/compare/v0.3.2...v0.3.3)

## v0.3.2 - May 10, 2024

**What's Changed**

-   Fix wavelength bug by @giswqs in [#27](https://github.com/opengeos/HyperCoast/pull/27)
-   Pin xarray version by @giswqs in [#28](https://github.com/opengeos/HyperCoast/pull/28)
-   Fix xr merge error by @giswqs in [#29](https://github.com/opengeos/HyperCoast/pull/29)

**Full Changelog**: [v0.3.1...v0.3.2](https://github.com/opengeos/HyperCoast/compare/v0.3.1...v0.3.2)

## v0.3.1 - May 09, 2024

**Full Changelog**: [v0.3.0...v0.3.1](https://github.com/opengeos/HyperCoast/compare/v0.3.0...v0.3.1)

## v0.3.0 - May 08, 2024

**What's Changed**

-   Add filter_pace function by @giswqs in [#21](https://github.com/opengeos/HyperCoast/pull/21)
-   Add grid pace function by @giswqs in [#22](https://github.com/opengeos/HyperCoast/pull/22)
-   Add fetch depth for docs by @giswqs in [#23](https://github.com/opengeos/HyperCoast/pull/23)
-   Add support for multi-band visualization by @giswqs in [#24](https://github.com/opengeos/HyperCoast/pull/24)
-   Add extract_pace function by @giswqs in [#25](https://github.com/opengeos/HyperCoast/pull/25)
-   Add spectral signature viz for PACE data by @giswqs in [#26](https://github.com/opengeos/HyperCoast/pull/26)

**Full Changelog**: [v0.2.0...v0.3.0](https://github.com/opengeos/HyperCoast/compare/v0.2.0...v0.3.0)

## v0.2.0 - May 05, 2024

**What's Changed**

-   Add support for reading and visualizing PACE data by @giswqs in [#20](https://github.com/opengeos/HyperCoast/pull/20)

**Full Changelog**: [v0.1.3...v0.2.0](https://github.com/opengeos/HyperCoast/compare/v0.1.3...v0.2.0)

## v0.1.3 - Apr 30, 2024

**What's Changed**

-   Move hvplot import into functions by @giswqs in [#18](https://github.com/opengeos/HyperCoast/pull/18)
-   [pre-commit.ci] pre-commit autoupdate by @pre-commit-ci in [#17](https://github.com/opengeos/HyperCoast/pull/17)
-   Add pace module by @giswqs in [#19](https://github.com/opengeos/HyperCoast/pull/19)

**Full Changelog**: [v0.1.2...v0.1.3](https://github.com/opengeos/HyperCoast/compare/v0.1.2...v0.1.3)

## v0.1.2 - Apr 25, 2024

**What's Changed**

-   Add demo gif by @bingqing-liu in [#15](https://github.com/opengeos/HyperCoast/pull/15)
-   Fix typos and add method bug by @giswqs in [#16](https://github.com/opengeos/HyperCoast/pull/16)

**Full Changelog**: [v0.1.1...v0.1.2](https://github.com/opengeos/HyperCoast/compare/v0.1.1...v0.1.2)

## v0.1.1 - Apr 22, 2024

**What's Changed**

-   Add an EMIT notebook by @giswqs in [#13](https://github.com/opengeos/HyperCoast/pull/13)
-   Fix dependency issue by @giswqs in [#14](https://github.com/opengeos/HyperCoast/pull/14)

**Full Changelog**: [v0.1.0...v0.1.1](https://github.com/opengeos/HyperCoast/compare/v0.1.0...v0.1.1)

## v0.1.0 - Apr 21, 2024

**What's Changed**

-   Improve support for visualizing EMIT data by @giswqs in [#10](https://github.com/opengeos/HyperCoast/pull/10)
-   Add ui module by @giswqs in [#11](https://github.com/opengeos/HyperCoast/pull/11)
-   Add support for displaying spectral signature interactively by @giswqs in [#12](https://github.com/opengeos/HyperCoast/pull/12)

**Full Changelog**: [v0.0.3...v0.1.0](https://github.com/opengeos/HyperCoast/compare/v0.0.3...v0.1.0)

## v0.0.3 - Apr 20, 2024

**What's Changed**

-   Fix typos by @giswqs in [#7](https://github.com/opengeos/HyperCoast/pull/7)
-   Add conda-forge installation instructions by @giswqs in [#8](https://github.com/opengeos/HyperCoast/pull/8)
-   Add support for visualizing EMIT data by @giswqs in [#9](https://github.com/opengeos/HyperCoast/pull/9)

**Full Changelog**: [v0.0.2...v0.0.3](https://github.com/opengeos/HyperCoast/compare/v0.0.2...v0.0.3)

## v0.0.2 - Apr 18, 2024

**What's Changed**

-   [pre-commit.ci] pre-commit autoupdate by @pre-commit-ci in [#4](https://github.com/opengeos/HyperCoast/pull/4)
-   Update readme by @Bingqing9027 in [#5](https://github.com/opengeos/HyperCoast/pull/5)
-   Add Map class by @giswqs in [#6](https://github.com/opengeos/HyperCoast/pull/6)

**New Contributors**

-   @pre-commit-ci made their first contribution in [#4](https://github.com/opengeos/HyperCoast/pull/4)
-   @Bingqing9027 made their first contribution in [#5](https://github.com/opengeos/HyperCoast/pull/5)
-   @giswqs made their first contribution in [#6](https://github.com/opengeos/HyperCoast/pull/6)

**Full Changelog**: [v0.0.1...v0.0.2](https://github.com/opengeos/HyperCoast/compare/v0.0.1...v0.0.2)

## v0.0.1 - Apr 08, 2024

**What's Changed**
**Full Changelog**: [v0.0.1](https://github.com/giswqs/HyperCoast/commits/v0.0.1)
