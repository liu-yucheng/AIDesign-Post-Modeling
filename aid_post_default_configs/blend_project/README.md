<!---
Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .
--->

# AIDesign-Post-Modeling Project Folder

A folder that holds the subfolders and files that an AIDesign-Post-Modeling project needs.

# Documentation Files

Texts.

## `README.md`

This file itself.

# Configuration Files

Texts.

## `blenders_config.json`

Blenders configuration.

Configuration items. Type `dict[str, typing.Union[dict, list, str, bool, int, float, None]]`.

Configuration item descriptions are listed below.

- `manual_seed`. Manual random seed. Type `typing.Union[None, int]`.
- `random_frags`. Random fragments. Type `bool`.
- `avoid_random_duplicates`. Type `bool`.
- `random_flipping`. Type `bool`.
- `random_rotating`. Type `bool`.
- `frag_resolution`. Fragment resolution in pixels. Type `int`. Range [2, ). Will be converted to the nearest bigger
  even number.
- `x_frag_count`. X-axis fragment count. Type `int`. Range [2, ).
- `y_frag_count`. Y-axis fragment count. Type `int`. Range [2, ).
- `save_frag_locations`. Whether to save the fragment source image locations. Type `bool`.
- `frag_resolution_overrides`. Fragment resolution override items. Type `dict`.
  - `apply`. Whether to apply the overrides and ignore the above `frag_resolution` item. Type `bool`.
  - `x_resolution`. X axis resolution in pixels. Type `int`. Range [2, ). Will be converted to the nearest bigger even
    number.
  - `y_resolution`. Y axis resolution in pixels. Type `int`. Range [2, ). Will be converted to the nearest bigger even
    number.
- `frags_grid`. Fragments grid configuration. Type `dict`.
  - `save`. Whether to save the fragments grid. Type `bool`.
  - `padding`. Type `int`. Range [0, ).
  - `padding_brightness`. Type `int`. Range [0, 255].
  - `padding_color_overrides`. Type `dict`.
    - `apply`. Whether to apply the overrides and ignore the above `padding_brightness` item. Type `bool`.
    - `red`. Type `int`. Range [0, 255].
    - `green`. Type `int`. Range [0, 255].
    - `blue`. Type `int`. Range [0, 255].
- `custom_gradient`. Custom gradient configuration. Type `dict`.
  - `enabled`. Whether to enable custom gradient. Type `bool`.
  - `coefficients`. Gradient polynomial coefficients. Type `list[float]`.
  - `exponents`. Gradient polynomial coefficients. Type `list[float]`.
- `quilt_assembly`. Guide aware quilt assembly configuration. Type `dict`.
  - `enabled`. Whether to use quilt assembly instead of the gradient blender. Type `bool`.
  - `output_width`. Output width in pixels. Type `int`. Range [0, ). The default is 15360.
    The value `0` derives the width from the tile grid.
  - `output_height`. Output height in pixels. Type `int`. Range [0, ). The default is 15360.
    The value `0` derives the height from the tile grid.
  - `overlap`. Fragment overlap in pixels. Type `int`. Range [0, half of the fragment resolution]. The value is a
    multiple of 4.
  - `candidate_count`. Random view sample count for each tile. Type `int`. Range [32, ).
  - `shortlist_count`. Coarse shortlist count for exact scoring. Type `int`. Range [4, ).
  - `top_k`. Explored choice count for the random tie break. Type `int`. Range [1, 8].
  - `usage_weight`. Penalty weight for repeated fragment view use. Type `float`. Range [0, ).
  - `allow_flipping`. Whether to enable horizontal flip variants. Type `bool`.
  - `allow_rotating`. Whether to enable quarter turn rotation variants. Type `bool`.
  - `feather`. Whether to smooth the minimum error cut mask. Type `bool`.
  - `vein_weight`. Weight of the luminance gradient continuity across each overlap seam. Type `float`. Range [0, ).
  - `cut_vein_weight`. Weight of the gradient penalty for the minimum error cut path. Type `float`. Range [0, ).
  - `spline_blend`. Whether to use the multiresolution spline blend for the overlap bands. Type `bool`.
  - `spline_scale`. Blur radius in pixels for the low-frequency spline band. Type `int`. Range [1, 64].
  - `png_compress_level`. Output Portable Network Graphics compression level. Type `int`. Range [0, 9].
  - `save_preview`. Whether to save the downsampled preview image. Type `bool`.
  - `preview_max_side`. Maximum preview side length in pixels. Type `int`. Range [64, ).
  - `save_comparison`. Whether to save the generated versus guide comparison image. Type `bool`.
  - `comparison_max_side`. Maximum side length of each comparison panel in pixels. Type `int`. Range [64, ).
  - `guide`. Guide image configuration. Type `dict`.
    - `enabled`. Whether to enable guide structure matching. Type `bool`.
    - `image_path`. Guide image file path or `null`. A relative path resolves against the blend project folder.
    - `structure_weight`. Weight of the guide structure match. Type `float`. Range [0, ).
    - `seam_weight`. Weight of the overlap seam match. Type `float`. Range [0, ).
    - `patch_grid`. Guide patch grid size. Type `int`. Range [4, 32]. The value is a multiple of 4.
    - `pixel_scale`. Integer synthesized pixels per guide pixel. Type `int`. Range [1, 64].
    - `max_guide_side`. Retained configuration compatibility setting. Type `int`. Range [256, ).
      The guide keeps its native pixel scale.
    - `layout_variation`. Smooth macro layout variation configuration. Type `dict`.
      - `enabled`. Whether to enable the smooth macro layout variation. Type `bool`.
      - `amplitude`. Displacement amplitude as a fraction of each canvas axis. Type `float`. Range [0, 0.3].
      - `wavelength`. Displacement wavelength as a fraction of the canvas. Type `float`. Range [0.15, 2].
      - `shift_x`. Global guide shift as a fraction of the canvas width. Type `float`. Range [-0.25, 0.25].
      - `shift_y`. Global guide shift as a fraction of the canvas height. Type `float`. Range [-0.25, 0.25].
      - `mode_count`. Number of low frequency wave modes. Type `int`. Range [1, 8].
      - `seed_offset`. Seed offset for the layout variation field. Type `int`. Range [0, ).
  - `appearance`. Appearance calibration configuration. Type `dict`.
    - `normalize_fragments`. Whether to normalize each fragment to a unit luminance contrast pattern. Type `bool`.
    - `covariance_match`. Whether to transfer the guide block color covariance to each tile. Type `bool`.
    - `target_mean`. Optional three channel target mean or `null`. Type `typing.Union[list[float], None]`.
    - `target_std`. Optional three channel target standard deviation or `null`. Type `typing.Union[list[float], None]`.
    - `reference_image`. Optional reference image path for target statistics or `null`. Type `typing.Union[str, None]`.
- `hierarchical_assembly`. Hierarchical multi-resolution assembly configuration. Type `dict`.
  - `enabled`. Whether to use hierarchical assembly. Type `bool`.
  - `output_size`. Final square output side length in pixels. Type `int`. Range [64, ). The value is a multiple of 4.
  - `image_count`. Number of output images in one session. Type `int`. Range [1, ).
  - `block_size`. Coarse block side length replaced by one fragment. Type `int`. Range [2, ).
  - `base_size`. Base guide side length in pixels. Type `int`. Range [2, ).
  - `base_pool_path`. Base guide image folder path or `null`. Type `typing.Union[str, None]`.
  - `base_images`. Optional base guide image paths. Type `list[str]`.
  - `external_guide_path`. Optional external guide image path blended into the base guide or `null`.
    Type `typing.Union[str, None]`.
  - `external_guide_weight`. Blend weight of the external guide at the base guide size. Type `float`. Range [0, 1].
  - `appearance_guide_path`. Optional appearance guide image path for low frequency appearance fusion or `null`.
    Type `typing.Union[str, None]`.
  - `appearance_guide_strength`. Appearance fusion blend weight. Type `float`. Range [0, 1].
  - `appearance_guide_low_resolution`. Maximum low resolution appearance grid side. Type `int`. Range [64, 4096].
  - `appearance_guide_detail_gain`. Gain for the synthesized high frequency detail. Type `float`. Range [0, 4].
  - `levels`. Ordered level list with `downscale` and `fragments_path` items. Type `list[dict]`.
  - `keep_intermediate`. Whether to keep intermediate level outputs. Type `bool`.

# Result Files

Texts and images.

## `Blended-From-<source>-Time-<time>.jpg`

**Note:** Not present until an AIDesign-Post-Modeling blending session completes.

Blended images.

## `Frags-From-<source>-Time-<time>.jpg`

**Note:** Not present until an AIDesign-Post-Modeling blending session with the configuration item
`frags_grid.save = true` completes.

Grids of fragments.

## `Blended-From-<source>-Time-<time>.png`, `Preview-From-<source>-Time-<time>.png`, and
`Quilt-Report-From-<source>-Time-<time>.json`

**Note:** Not present until an AIDesign-Post-Modeling blending session with `quilt_assembly.enabled = true` completes.

Quilt output image, preview image, and JSON report.

## `log.txt`

**Note:** Not present until an AIDesign-Post-Modeling blending session completes.

Log.
