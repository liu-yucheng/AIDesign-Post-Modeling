<!---
Copyright 2021-2026 Yucheng Liu. Under the AGPL 3.0 License.
AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .
-->

# AIDesign-Post-Modeling

AIDesign post-modeling application for blending image fragments into images.

# Installation

This application uses `uv` and Python 3.12.

1. Go to the root directory of this repository.
2. If you use a graphical interface, open a command line window in this directory.
3. Run `uv sync`.
   This command creates `.venv`, installs the project in editable mode, and installs the dependencies from
   `pyproject.toml`.
4. Run `uv run aid-post help` to check the command installation.

The project metadata and dependency pins are in `pyproject.toml` and `uv.lock`.

# Usage

Run the application from the repository root with `uv run aid-post <command> ...`.

- `uv run aid-post help` shows the command help page.
- `uv run aid-post info` shows the package information.
- `uv run aid-post create <path-to-project>` creates a blend project with the default configuration.
- `uv run aid-post status` shows the application status.
- `uv run aid-post project <path-to-project>` selects the blend project for the next session.
- `uv run aid-post frags <path-to-frags>` selects the fragment folder for the next session.
- `uv run aid-post start` starts a session.
- `uv run aid-post reset` resets the app data.

# Help Page

```text
Usage: aid-post <command> ...
==== Commands ====
help:
    When:   You need help info. For example, now.
    How-to: aid-post help
info:
    When:   You need package info.
    How-to: aid-post info
create:
    When:   You create a new blend project with the defaults.
    How-to: aid-post create <path-to-project>
status:
    When:   You check the application status.
    How-to: aid-post status
project:
    When:   You select the blend project for the next session.
    How-to: aid-post project <path-to-project>
frags:
    When:   You select the folder of fragments for the next session.
    How-to: aid-post frags <path-to-frags>
start:
    When:   You start a session.
    How-to: aid-post start
    Notes:  You will be prompted with the command status. You need to confirm to continue.
reset:
    When:   You want to reset the app data.
    How-to: aid-post reset
    Notes:  You will lose the current app data after the reset.
```

# Features

- Creates blend projects from the default blender configuration.
- Arranges image fragments on a canvas with configurable fragment counts and resolutions.
- Supports random fragment selection, random flipping, and random rotation.
- Supports square and rectangular fragments with gradient blend functions.
- Writes the blended output images and a log file to the project folder.
- Provides a guide-aware quilt assembly mode for generated fragments.
- Provides a hierarchical multi-resolution assembly mode that expands a small generated base image through
  successive 4 by 4 quilt levels with fixed integer guide pixel scales.
- Supports integer guide pixel scales, so a coarse guide image can cover a larger synthesized canvas without
  materializing an upscaled guide copy.
- Supports an optional external guide image blended into the hierarchical base guide.
- Supports low-frequency appearance fusion from an external guide with synthesized high-frequency detail
  at every hierarchical level.
- Normalizes fragment contrast and transfers guide block statistics to each fragment.
- Adds a seeded smooth layout variation so the macro layout differs slightly from the guide while local micro
  statistics and structure stay matched to the guide.
- Selects fragments by overlap seam match, guide structure match, vein continuity match, and usage balance.
- Joins neighboring fragments with minimum error cuts that route along low-gradient paths and optional mask feathering.
- Fuses overlap seams with a multiresolution spline blend that spreads low-frequency tone changes and keeps
  high-frequency vein detail crisp.
- Transfers the guide block color covariance to each fragment so that the natural mineral color correlations stay
  intact.
- Streams very large Portable Network Graphics outputs with bounded memory use.
- Synthesizes images at any output resolution while the guide image keeps a fixed pixel scale of one guide pixel per
  synthesized pixel, with a default output size of 15360 by 15360 pixels.
- Samples a full canvas guide directly without tiling, and extends a smaller guide with a seamless periodic mirrored
  mosaic when the synthesized canvas is larger than the guide.
- Writes a full resolution image, a lower resolution preview image, a generated versus guide comparison image at a
  medium resolution, and a JSON report that records size, timing, and statistics.

# Dependencies

See `pyproject.toml` and `uv.lock`.

# Testing

Run `uv run pytest` to execute the test suite.
Run `uv run python test_all.py` to execute the same tests with the unittest runner.

# Documentation

The project documentation is in the `docs/` directory.

- [Documentation index](docs/README.md)
- [User guide](docs/user-guide.md)
- [Architecture](docs/architecture.md)
- [Development guide](docs/development.md)

# Other `README` Files

Other `README.*` files in this repository are listed below.

- [Blend project `README`](aid_post_default_configs/blend_project/README.md)

# Code Style

The source code follows the Google Python Style Guide and the repository style guides in `__styles__/`.

Use `uv run ruff format .` for formatting and imports.
Use `uv run ruff check .` for lint checks.
The maximum line length is 119 characters.

## Copyright

### Textual and Code Contents

```text
Copyright (C) 2021-2026 Yucheng Liu. Under the AGPL 3.0 License.
AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .
```

- [The AGPL 3.0 License.](./LICENSE)

### Non-textual or Non-code Contents

```text
Copyright (C) 2021-2026 Yucheng Liu. Under the CC-BY-SA 4.0 License.
CC-BY-SA 4.0 License: https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt .
```

- [The CC-BY-SA 4.0 License.](./license-2)
