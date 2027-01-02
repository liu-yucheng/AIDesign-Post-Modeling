# AIDesign-Post-Modeling User Guide

# Installation

AIDesign-Post-Modeling uses `uv` and Python 3.12.

1. Open a command line window in the repository root.
2. Run `uv sync`.
   This command creates `.venv`, installs `aid_post` in editable mode, and installs the dependencies.
3. Run `uv run aid-post help` to verify the command installation.

# Commands

All commands run through the `aid-post` console script.

```text
uv run aid-post <command> ...
```

- `help` prints the command help page.
- `info` prints the package version, author, license, and description.
- `create <path-to-project>` copies the default blend project folder to the target path.
- `status` prints the current project and fragment selections.
- `project <path-to-project>` selects the blend project for the next session.
- `frags <path-to-frags>` selects the fragment folder for the next session.
- `start` starts a blending session.
- `reset` restores the default app data.

The `start` command shows the active configuration and asks for confirmation.
Press Enter to accept the default answer.

# Session Workflow

1. Run `uv run aid-post create <path-to-project>` to create a blend project.
2. Run `uv run aid-post frags <path-to-frags>` to select the fragment folder.
3. Run `uv run aid-post project <path-to-project>` to select the blend project.
4. Edit `blenders_config.json` in the project folder if needed.
5. Run `uv run aid-post start` to produce the blended images.

# Blenders Configuration

The blend project folder contains `blenders_config.json`.

The configuration fields are:

- `manual_seed` is the optional random seed.
- `random_frags` enables random fragment selection.
- `avoid_random_duplicates` prevents duplicate random fragment choices when possible.
- `random_flipping` enables random horizontal and vertical flipping.
- `random_rotating` enables random 180-degree rotation.
- `frag_resolution` is the square fragment resolution in pixels.
- `x_frag_count` is the horizontal fragment count.
- `y_frag_count` is the vertical fragment count.
- `save_frag_locations` saves the source image location of each fragment.
- `frag_resolution_overrides` sets a separate horizontal and vertical fragment resolution.
- `frags_grid` controls the optional fragment grid image and its padding.
- `custom_gradient` controls the optional custom polynomial blend gradient.

# Results

The session writes the following files to the blend project folder:

- `Blended-From-<source>-Time-<time>.jpg` contains the blended images.
- `Frags-From-<source>-Time-<time>.jpg` contains the fragment grid when `frags_grid.save` is true.
- `Frag-Locations-From-<source>-Time-<time>.txt` contains the fragment locations when `save_frag_locations` is true.
- `log.txt` contains the session log.

# Quilt Assembly Mode

The `quilt_assembly` section selects the large texture assembly mode.
Set `quilt_assembly.enabled` to `true` to use this mode instead of the gradient blender.
The quilt mode requires square fragments and uses `frag_resolution` as the tile size.

The configuration fields are:

- `output_width` and `output_height` are the requested output size in pixels.
  The default output size is 15360 by 15360 pixels.
  The value `0` derives the axis size from `x_frag_count` or `y_frag_count`.
- `overlap` is the overlap width in pixels.
  The value is a multiple of 4 from 0 to half of the tile size.
- `candidate_count` is the random view sample count for each tile.
- `shortlist_count` is the coarse shortlist count that receives exact scoring.
- `top_k` is the explored choice count for the random tie break.
- `usage_weight` penalizes repeated use of one fragment view.
- `allow_flipping` and `allow_rotating` enable the dihedral transform set.
- `feather` smooths the minimum error cut mask.
- `vein_weight` weights the luminance gradient continuity across each overlap seam.
- `cut_vein_weight` weights the gradient penalty that steers the cut path along low-gradient paths.
- `spline_blend` enables multiresolution spline fusion of the overlap bands.
- `spline_scale` is the blur radius in pixels for the low-frequency spline band.
- `png_compress_level` sets the Portable Network Graphics compression level from 0 to 9.
- `save_preview` and `preview_max_side` control the downsampled preview image.
- `save_comparison` controls the generated versus guide comparison image.
- `comparison_max_side` sets the maximum side length of each panel in the comparison image.
  The comparison resolution stays between the full output resolution and the preview resolution.
  The session clamps the comparison panel side length so that the side by side comparison stays smaller than the full
  output resolution.
- `guide` holds the optional guide configuration.
  - `enabled` enables guide structure matching.
  - `image_path` is the guide image path.
    A relative path resolves against the blend project folder.
  - `structure_weight` weights the guide structure match.
  - `seam_weight` weights the overlap seam match.
  - `patch_grid` is the guide patch grid size.
  - `max_guide_side` is retained for configuration compatibility.
    The guide is not resized, so the guide and synthesized image keep the same pixel scale.
  - `layout_variation` holds the macro layout variation configuration.
    - `enabled` enables the smooth macro layout variation.
    - `amplitude` is the smooth displacement amplitude as a fraction of each canvas axis.
    - `wavelength` is the smooth displacement wavelength as a fraction of the canvas.
    - `shift_x` and `shift_y` are global guide shifts as fractions of the canvas axes.
    - `mode_count` is the number of low frequency wave modes.
    - `seed_offset` is the seed offset for the layout variation field.
- `appearance` holds the appearance calibration configuration.
  - `normalize_fragments` normalizes each fragment to a unit luminance contrast pattern.
  - `covariance_match` transfers the guide block three channel color covariance to each tile.
  - `target_mean` and `target_std` are optional three channel target statistics.
  - `reference_image` is an optional image path for target statistics.

The guide supplies the coarse layout and local color statistics.
The fragments supply all output texture detail.
The guide image keeps its native pixel scale: one pixel in the synthesized image maps to one pixel in the guide image.
The synthesized output size is independent of the guide image size.
When the guide image covers the full synthesized canvas, the session samples the guide directly without a periodic
mosaic, so the output keeps the natural non-repeating guide texture.
When the output region extends beyond a smaller guide image, the session samples a seamless periodic mirrored mosaic
of the guide at the same pixel scale.
Use an enriched guide image with a side length at least as large as the canvas to remove guide repetition from a
large output.
When `layout_variation.enabled` is true, the session samples the guide through a smooth seeded displacement field.
The displaced guide lookup changes the macro feature positions and shapes by a small controlled amount.
The displaced guide lookup keeps each local guide block statistics and structure patch, so the micro features stay the
same as the guide.
The guide image receives reflected padding before the displaced lookup, so the border regions keep valid micro texture
without clamping streaks.
The session selects fragments that match the guide structure and the neighbor overlap.
The overlap match includes luminance gradient continuity at the seam, so mineral veins can continue from one tile
to the next.
The session joins neighboring fragments with minimum error cuts.
The cut path receives a gradient penalty, so the cut prefers low-gradient paths instead of slicing strong veins.
The session blends the overlap bands with a multiresolution spline.
The wide low-frequency band blends gradual tone and cloudiness changes, and the narrow high-frequency band keeps
sharp vein detail.
The guide block color covariance steers the channel mixing of each tile, so the color correlation of the mineral
palette stays consistent with the guide.
The session writes the full resolution quilt output as `Blended-From-<source>-Time-<time>.png`.
The session writes the lower resolution preview as `Preview-From-<source>-Time-<time>.png`.
The session writes the generated versus guide comparison as `Comparison-From-<source>-Time-<time>.png`.
The left panel contains the generated image and the right panel contains the aligned guide image.
The session writes the report as `Quilt-Report-From-<source>-Time-<time>.json`.

# Hierarchical Assembly Mode

The `hierarchical_assembly` section selects recursive multi-resolution synthesis.
Set `hierarchical_assembly.enabled` to `true` to use this mode instead of the single quilt assembly mode.
The hierarchy uses the `quilt_assembly` section for overlap, candidate, appearance, guide, and output settings.
The hierarchical mode reads the following fields:

- `output_size` is the final square output side length in pixels.
- `image_count` is the number of output images in one session.
- `block_size` is the coarse block side length replaced by one fragment.
- `base_size` is the starting generated guide side length in pixels.
- `base_pool_path` is the fallback folder of base guide images.
- `base_images` is the optional list of base guide images.
- `external_guide_path` is the optional external guide image blended into the base guide.
- `external_guide_weight` is the external guide blend weight in the range from 0 to 1.
- `appearance_guide_path` is the optional appearance guide image for low-frequency appearance fusion.
- `appearance_guide_strength` is the appearance fusion blend weight in the range from 0 to 1.
- `appearance_guide_low_resolution` is the maximum low-resolution appearance grid side in pixels.
- `appearance_guide_detail_gain` is the gain for the synthesized high-frequency detail.
- `levels` is the ordered list of level objects with `downscale` and `fragments_path` fields.
- `keep_intermediate` keeps the intermediate level outputs in the hidden work folder.

Each level expands the previous guide image by the integer ratio from the fragment resolution and the block size.
The previous level result is the guide for the next level.
The guide uses `guide.pixel_scale` so one guide pixel maps to the configured number of synthesized pixels.
Each level applies the guide-aware quilt selection, appearance calibration, minimum error cuts, and spline blend.
The session writes one `Blended-From-<source>-Time-<time>.png` file per output image.
The session writes the project report as `Hierarchical-Report-Time-<time>.json`.
