# AIDesign-Post-Modeling Architecture

# Package Layout

```text
aid_post/
  __init__.py
  exes/
    __init__.py
    create.py
    frags.py
    help.py
    info.py
    project.py
    reset.py
    start.py
    status.py
  libs/
    blenders.py
    configs.py
    contexts.py
    defaults.py
    grads.py
    hierarchy.py
    pack_info.py
    png_stream.py
    quilters.py
    utils.py
  tests/
    test_as_blackbox.py
aid_post_default_configs/
  app_data/
  blend_project/
  default_frags/
  test_data/
docs/
```

# Command Layer

`aid_post/exes/__init__.py` is the main command entry point.
It reads the first argument and dispatches to one command executable in `aid_post/exes/`.

The command executables read and write the app data in `.aid_post_appdata/`.
The default app data file is in `aid_post_default_configs/app_data/`.

# Library Layer

`aid_post/libs/blenders.py` defines the `Blender` class.
The class reads the project configuration, prepares the fragments, allocates the canvas matrices, blends the fragment
blocks, and saves the output images.
When `hierarchical_assembly.enabled` is true, the class delegates the work to `HierarchicalAssembler`.
Otherwise, when `quilt_assembly.enabled` is true, the class delegates the work to `QuiltAssembler`.

`aid_post/libs/quilters.py` defines the `QuiltAssembler` class for guide-aware large texture assembly.
The guide configuration supports an integer `pixel_scale`, so a coarse guide image can cover a larger
synthesized canvas at a fixed integer scale.

`aid_post/libs/hierarchy.py` defines the `HierarchicalAssembler` class.
The class starts from a base guide image and runs one guide-aware quilt level per configured level.
Each level uses the previous level output as its coarse guide.

`aid_post/libs/quilters.py` also provides the natural fusion helpers: luminance gradients, box blur for the
multiresolution spline bands, and the covariance color transfer transform.

`aid_post/libs/png_stream.py` defines the `PngStreamWriter` class for streaming Portable Network Graphics output.

`aid_post/libs/configs.py` defines the `Config` base class and the `BlendersConfig` class.
`BlendersConfig.verify` clamps and converts the configuration values to valid types and ranges.

`aid_post/libs/grads.py` defines the gradient functions:

- `GradFunc` is the base class with a linear unity default.
- `LU` is the linear unity gradient function.
- `Poly1V` is a one-variable polynomial gradient function.

`aid_post/libs/contexts.py` defines `BlenderContext` and the context data objects.

`aid_post/libs/defaults.py` defines the default folder paths and config file names.

`aid_post/libs/pack_info.py` reads the package metadata at runtime.

`aid_post/libs/utils.py` provides JSON input and output helpers, the dot-access dictionary, logging helpers,
clamping helpers, random boolean generation, and timed input.

# Blending Pipeline

The `Blender` class runs the following pipeline:

1. Read `blenders_config.json` from the blend project folder.
2. Verify and parse the configuration values.
3. Set the random seed from the configuration or from the system entropy.
4. Read the fragment images and resample them to the configured fragment size.
5. Build the fragment selection matrix and the blend weight matrices.
6. Prepare the output canvas.
7. Blend each fragment block into the canvas.
8. Save the blended output images and the log file.

# Quilt Assembly Pipeline

The `QuiltAssembler` class runs the following pipeline:

1. Resolve the tile size, overlap, tile grid, canvas size, and crop offsets.
2. Load the fragment pool and compute the pool color statistics.
3. Normalize each fragment to a per-channel unit contrast pattern.
4. Load the optional guide image at its native pixel scale.
   When the guide covers the full canvas, keep its compact byte array for direct non-repeating sampling.
   When the guide is smaller than the canvas, build its seamless mirrored periodic mosaic and its integral images.
5. Build the seeded smooth layout variation displacement field when enabled.
   The guide and synthesized canvas share a pixel scale of one guide pixel per synthesized pixel, so the output
   resolution does not change the guide feature scale.
6. Build the dihedral transform views and coarse seam and patch descriptors.
7. For each tile, sample the guide at the displaced position for local statistics and structure, sample candidate
   views, and score them by overlap seam error, guide structure error, and usage.
8. Score the shortlist with exact seam errors, luminance gradient continuity, guide structure error, and usage, and
   choose the candidate.
9. Render the chosen tile with the guide block statistics or the global target statistics.
   When covariance matching is enabled, transform the tile color covariance to the guide block color covariance.
10. Composite the tile with minimum error cuts, an optional gradient penalty on the cut path, a smoothed mask, and a
    multiresolution spline blend of the overlap bands.
11. Emit completed canvas rows through the crop window to the streaming image writer.
12. Write the preview image, the generated versus guide comparison image, and the JSON report.

The hierarchical pipeline runs the following steps for each output image:

1. Resolve the base guide image at `base_size` by `base_size` pixels.
   When `external_guide_path` is set, resize the external guide to the base size and blend it with the base guide
   by `external_guide_weight`.
2. Expand the layout size by the integer ratio from the fragment resolution and the block size for each level.
3. Run the guide-aware quilt assembler with the previous level image as a coarse guide and the level fragments as
   the fragment pool.
4. When `appearance_guide_path` is set, fuse the low-frequency appearance of the guide with the
   synthesized high-frequency detail at each level.
5. Write the intermediate level image beneath the project hidden work folder and keep it when requested.
6. Write the final level image, refreshed preview, refreshed comparison, and per-level report to the project folder.
7. Write the hierarchical session report with the run records and timings.

The `layout_variation` settings build two smooth displacement grids over the tile grid from a seeded sum of low
frequency sine waves and a global shift.
The guide lookup applies the displacement to the tile sampling origin before it reads the block statistics and the
local structure patch.
The guide image stays at its native pixel scale.
A guide that covers the full canvas is sampled directly, so guide lookups do not repeat or mirror any feature.
A smaller guide uses a periodic mirrored mosaic, so guide lookups work for any synthesized resolution, including
regions outside the original guide bounds.
The report records the sampling mode as `full_frame` or `periodic_mosaic`.
The output macro layout therefore differs slightly from the guide, while each tile keeps the micro statistics and
micro structure of the guide block that it samples.

The row buffer holds one tile height of canvas rows.
The streaming writer compresses image rows directly, so the memory cost does not grow with the output height.
The preview accumulator and the comparison accumulator stream the same output rows into a low resolution preview and
a medium resolution generated versus guide comparison.

# Gradient Functions

A gradient function maps a normalized coordinate value to a blend weight in the range from 0 to 1.

`Blender` uses the gradient function to combine adjacent fragments smoothly.
When `custom_gradient.enabled` is true, the application builds a `Poly1V` function from the configured coefficients and
exponents.
Otherwise, the application uses the `LU` function.

# Configuration Classes

The `BlendersConfig` class validates the following groups:

- The random seed and random operation switches.
- The fragment resolution and fragment count values.
- The fragment resolution override values.
- The fragment grid save option, padding, and padding color.
- The custom gradient coefficients and exponents.

The class clamps each value into the supported range and converts numeric values to the expected type.

# Result Handling

The blender writes images with Pillow and NumPy arrays.
The fragment grid image is optional.
The fragment location record is optional.
The log file records the parsed configuration, fragment information, and progress messages.
