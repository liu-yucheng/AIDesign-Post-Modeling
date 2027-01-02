"""Tests for the quilt assembly pipeline."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import json
import pathlib

import numpy
from PIL import Image

from aid_post.libs import blenders, configs, defaults, png_stream, quilters


def _load_default_config():
    """Load the default blenders configuration.

    Returns:
        Configuration dictionary copy.
    """
    location = pathlib.Path(defaults.default_blend_project_path) / defaults.blenders_config_name
    return json.loads(location.read_text(encoding="utf-8"))


def _write_fragments(folder, count, tile_size, seed):
    """Write synthetic striped fragments into a folder.

    Args:
        folder: output folder path.
        count: number of fragment files.
        tile_size: square fragment size in pixels.
        seed: random seed integer.
    """
    folder.mkdir(parents=True, exist_ok=True)
    random = numpy.random.default_rng(seed)
    coordinates = numpy.arange(tile_size, dtype=numpy.float32)
    grid_x, grid_y = numpy.meshgrid(coordinates, coordinates)

    for index in range(count):
        base = random.uniform(60.0, 190.0, size=3).astype(numpy.float32)
        angle = random.uniform(0.0, numpy.pi)
        phase = random.uniform(0.0, 2.0 * numpy.pi)
        frequency = random.uniform(0.15, 0.35)
        wave = numpy.sin(2.0 * numpy.pi * frequency * (grid_x * numpy.cos(angle) + grid_y * numpy.sin(angle)) + phase)
        image = base[None, None, :] + wave[:, :, None] * random.uniform(15.0, 40.0)
        array = numpy.clip(numpy.rint(image), 0, 255).astype(numpy.uint8)
        Image.fromarray(array, mode="RGB").save(folder / f"fragment_{index:03d}.png")


def _merge_settings(target, updates):
    """Recursively merge update settings into a target dictionary.

    Args:
        target: configuration dictionary to modify.
        updates: dictionary of update values.
    """
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_settings(target[key], value)
        else:
            target[key] = value


def _run_blender(fragments, project):
    """Run the blender preparation and blending without console input.

    Args:
        fragments: fragment folder path.
        project: blend project folder path.
    """
    blender = blenders.Blender(str(fragments), str(project), [], 1)
    blender.prep()
    blender.blend()


def _quilt_project(fragments, project, settings, overrides=None):
    """Create a quilt project and run it.

    Args:
        fragments: fragment folder path.
        project: output project folder path.
        settings: quilt assembly setting overrides.
        overrides: optional top level configuration overrides.

    Returns:
        Project folder path.
    """
    project.mkdir(parents=True, exist_ok=True)
    config = _load_default_config()
    config["manual_seed"] = 20261227
    config["save_frag_locations"] = False

    _merge_settings(config["quilt_assembly"], settings)

    if overrides:
        config.update(overrides)

    (project / "blenders_config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")
    _run_blender(fragments, project)
    return project


def _find_one(folder, pattern):
    """Find one file matching a pattern.

    Args:
        folder: folder path.
        pattern: glob pattern.

    Returns:
        Path of the first match or None.
    """
    matches = sorted(pathlib.Path(folder).glob(pattern))
    return matches[0] if matches else None


def test_png_stream_writer_roundtrip(tmp_path):
    """Test that the streaming writer produces a valid lossless image."""
    random = numpy.random.default_rng(11)
    array = random.integers(0, 256, size=(37, 23, 3), dtype=numpy.uint8)
    location = tmp_path / "stream.png"

    with png_stream.PngStreamWriter(location, 23, 37, compress_level=6) as writer:
        writer.write_rows(array[:5])
        writer.write_rows(array[5:20])
        writer.write_rows(array[20:])

    with Image.open(location) as image:
        loaded = numpy.asarray(image.convert("RGB"))

    assert loaded.shape == array.shape
    assert numpy.array_equal(loaded, array)


def test_blenders_config_adds_quilt_defaults():
    """Test that the configuration verifier inserts quilt defaults."""
    config = _load_default_config()
    config.pop("quilt_assembly", None)
    verified = configs.BlendersConfig.verify(config)
    quilt = verified["quilt_assembly"]
    assert quilt["enabled"] is False
    assert quilt["overlap"] % 4 == 0
    assert quilt["guide"]["enabled"] is False
    assert quilt["guide"]["layout_variation"]["enabled"] is True
    assert quilt["guide"]["layout_variation"]["amplitude"] == 0.05
    assert quilt["appearance"]["normalize_fragments"] is True
    assert quilt["vein_weight"] == 0.5
    assert quilt["cut_vein_weight"] == 0.5
    assert quilt["spline_blend"] is True
    assert quilt["spline_scale"] == 4
    assert quilt["appearance"]["covariance_match"] is True


def test_box_blur_preserves_constant_arrays():
    """Test that the box blur keeps a constant array unchanged and is symmetric."""
    constant = numpy.full((16, 12, 3), 37.0, dtype=numpy.float32)
    constant[:, :, 1] = 91.0
    constant[:, :, 2] = 203.0
    blurred = quilters._box_blur(constant, 3)
    assert blurred.shape == constant.shape
    assert numpy.allclose(blurred, constant, atol=1e-4)

    random = numpy.random.default_rng(23).uniform(0.0, 255.0, size=(16, 12, 3)).astype(numpy.float32)
    one_pass = quilters._box_blur(random, 2)
    forward = quilters._box_blur(one_pass, 2)
    backward = quilters._box_blur(quilters._box_blur(random[::-1, ::-1, :], 2)[::-1, ::-1, :], 2)
    assert numpy.allclose(forward, backward, atol=1e-3)


def test_color_transfer_transform_matches_target_covariance():
    """Test that the color transfer transform maps a whitened tile to target covariance."""
    random = numpy.random.default_rng(29)
    tile = random.normal(size=(24, 24, 3)).astype(numpy.float32)
    tile = tile - tile.mean(axis=(0, 1), keepdims=True)
    deviation = tile.std(axis=(0, 1), keepdims=True)
    tile = (tile / deviation).astype(numpy.float32)
    target = numpy.array([[4.0, 1.5, -0.5], [1.5, 2.0, 0.25], [-0.5, 0.25, 1.0]], dtype=numpy.float32)
    transform = quilters._color_transfer_transform(tile, target)
    transformed = tile.reshape(-1, 3) @ transform
    covariance = (transformed.T @ transformed) / float(transformed.shape[0])
    expected = target.copy()
    diagonal = numpy.diag(expected).copy()

    for channel in range(3):
        if diagonal[channel] < 1.0:
            scale = 1.0 / numpy.sqrt(max(float(diagonal[channel]), 1e-6))
            expected[channel, :] *= scale
            expected[:, channel] *= scale

    expected = expected + numpy.eye(3, dtype=numpy.float32) * 1e-3
    assert numpy.allclose(covariance, expected, atol=1e-2)


def test_natural_blending_options_change_output(tmp_path):
    """Test that spline blending and vein settings change the blend result."""
    fragments = tmp_path / "fragments"
    _write_fragments(fragments, 16, 16, 31)
    base_settings = {
        "enabled": True,
        "output_width": 48,
        "output_height": 32,
        "overlap": 8,
        "candidate_count": 32,
        "shortlist_count": 4,
        "top_k": 2,
        "usage_weight": 0.02,
        "save_preview": False,
    }
    smooth_settings = dict(base_settings)
    smooth_settings.update({"spline_blend": True, "spline_scale": 2, "vein_weight": 0.5, "cut_vein_weight": 0.5})
    plain_settings = dict(base_settings)
    plain_settings.update({"spline_blend": False, "vein_weight": 0.0, "cut_vein_weight": 0.0})
    smooth_project = _quilt_project(fragments, tmp_path / "smooth", smooth_settings, overrides={"frag_resolution": 16})
    plain_project = _quilt_project(fragments, tmp_path / "plain", plain_settings, overrides={"frag_resolution": 16})
    smooth_image = _find_one(smooth_project, "Blended-From-*.png")
    plain_image = _find_one(plain_project, "Blended-From-*.png")

    with Image.open(smooth_image) as image:
        smooth_array = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)

    with Image.open(plain_image) as image:
        plain_array = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)

    assert smooth_array.shape == plain_array.shape == (32, 48, 3)
    assert not numpy.array_equal(smooth_array, plain_array)

    def seam_gradient(array):
        """Return the mean horizontal gradient at tile seam columns."""
        gradient = numpy.abs(numpy.diff(array, axis=1)).mean(axis=(0, 2))
        seam_columns = [7, 15, 23, 31, 39]
        return float(gradient[seam_columns].mean())

    assert seam_gradient(smooth_array) <= seam_gradient(plain_array) + 1e-3


def test_quilt_assembler_writes_requested_size(tmp_path):
    """Test quilt assembly output size, report, preview, and determinism."""
    fragments = tmp_path / "fragments"
    _write_fragments(fragments, 16, 16, 5)
    settings = {
        "enabled": True,
        "output_width": 48,
        "output_height": 32,
        "overlap": 8,
        "candidate_count": 32,
        "shortlist_count": 4,
        "top_k": 2,
        "usage_weight": 0.02,
        "save_preview": True,
        "preview_max_side": 64,
    }
    project = _quilt_project(fragments, tmp_path / "project", settings, overrides={"frag_resolution": 16})
    image_path = _find_one(project, "Blended-From-*.png")
    preview_path = _find_one(project, "Preview-From-*.png")
    report_path = _find_one(project, "Quilt-Report-*.json")
    assert image_path is not None
    assert preview_path is not None
    assert report_path is not None

    with Image.open(image_path) as image:
        first = numpy.asarray(image.convert("RGB"))

    assert first.shape == (32, 48, 3)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["output_size"] == {"width": 48, "height": 32}
    assert report["tile_grid"]["total"] > 0

    second_project = _quilt_project(
        fragments, tmp_path / "project_second", settings, overrides={"frag_resolution": 16}
    )
    second_image_path = _find_one(second_project, "Blended-From-*.png")

    with Image.open(second_image_path) as image:
        second = numpy.asarray(image.convert("RGB"))

    assert numpy.array_equal(first, second)


def test_quilt_assembler_with_guide_and_reference(tmp_path):
    """Test guide structure matching and reference appearance calibration."""
    fragments = tmp_path / "fragments"
    _write_fragments(fragments, 24, 16, 9)
    guide = numpy.zeros((24, 40, 3), dtype=numpy.uint8)
    guide[:, :, 0] = numpy.linspace(60, 180, 40, dtype=numpy.float32)[None, :]
    guide[:, :, 1] = 120
    guide[:, :, 2] = numpy.linspace(180, 80, 24, dtype=numpy.float32)[:, None]
    guide_path = tmp_path / "guide.png"
    Image.fromarray(guide, mode="RGB").save(guide_path)

    reference = tmp_path / "reference.png"
    Image.fromarray(guide, mode="RGB").resize((80, 48), resample=Image.BILINEAR).save(reference)

    settings = {
        "enabled": True,
        "output_width": 48,
        "output_height": 32,
        "overlap": 8,
        "candidate_count": 48,
        "shortlist_count": 4,
        "top_k": 2,
        "usage_weight": 0.02,
        "guide": {"enabled": True, "image_path": "../guide.png", "structure_weight": 1.0, "patch_grid": 8},
        "appearance": {"normalize_fragments": True, "reference_image": "../reference.png"},
    }
    project = _quilt_project(fragments, tmp_path / "project", settings, overrides={"frag_resolution": 16})
    image_path = _find_one(project, "Blended-From-*.png")
    report_path = _find_one(project, "Quilt-Report-*.json")
    assert image_path is not None
    assert report_path is not None

    with Image.open(image_path) as image:
        output = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["guide"]["enabled"] is True
    assert output.shape == (32, 48, 3)
    guide_mean = guide.reshape(-1, 3).mean(axis=0)
    output_mean = output.reshape(-1, 3).mean(axis=0)
    assert numpy.allclose(output_mean, guide_mean, atol=35.0)


def test_layout_variation_changes_macro_and_keeps_micro(tmp_path):
    """Test that layout variation changes macro layout while keeping micro statistics."""
    fragments = tmp_path / "fragments"
    _write_fragments(fragments, 24, 16, 17)
    guide = numpy.zeros((32, 48, 3), dtype=numpy.uint8)
    guide[:, :24, :] = [80, 90, 110]
    guide[:, 24:, :] = [160, 150, 130]
    guide[8:24, 16:32, :] = [130, 120, 100]
    guide_path = tmp_path / "guide.png"
    Image.fromarray(guide, mode="RGB").save(guide_path)

    base_settings = {
        "enabled": True,
        "output_width": 48,
        "output_height": 32,
        "overlap": 8,
        "candidate_count": 48,
        "shortlist_count": 4,
        "top_k": 2,
        "usage_weight": 0.02,
        "guide": {"enabled": True, "image_path": "../guide.png", "structure_weight": 1.0, "patch_grid": 8},
    }
    fixed_settings = dict(base_settings)
    fixed_settings["guide"] = dict(base_settings["guide"])
    fixed_settings["guide"]["layout_variation"] = {"enabled": False}
    fixed_project = _quilt_project(
        fragments, tmp_path / "project_fixed", fixed_settings, overrides={"frag_resolution": 16}
    )
    fixed_image = _find_one(fixed_project, "Blended-From-*.png")

    varied_settings = dict(base_settings)
    varied_settings["guide"] = dict(base_settings["guide"])
    varied_settings["guide"]["layout_variation"] = {
        "enabled": True,
        "amplitude": 0.2,
        "wavelength": 0.4,
        "shift_x": 0.15,
        "shift_y": -0.1,
        "mode_count": 3,
        "seed_offset": 7919,
    }
    varied_project = _quilt_project(
        fragments, tmp_path / "project_varied", varied_settings, overrides={"frag_resolution": 16}
    )
    varied_image = _find_one(varied_project, "Blended-From-*.png")
    varied_report = json.loads(_find_one(varied_project, "Quilt-Report-*.json").read_text(encoding="utf-8"))

    with Image.open(fixed_image) as image:
        fixed_array = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)

    with Image.open(varied_image) as image:
        varied_array = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)

    assert not numpy.array_equal(fixed_array, varied_array)
    variation = varied_report["guide"]["layout_variation"]
    assert variation["enabled"] is True
    assert variation["maximum_displacement_x"] > 0.0
    assert variation["maximum_displacement_y"] > 0.0

    guide_array = guide.astype(numpy.float32)
    guide_std = float(guide_array.std())
    varied_std = float(varied_array.std())
    assert 0.55 * guide_std <= varied_std <= 1.6 * guide_std
    output_mean = varied_array.reshape(-1, 3).mean(axis=0)
    guide_mean = guide_array.reshape(-1, 3).mean(axis=0)
    assert numpy.allclose(output_mean, guide_mean, atol=25.0)

    second_project = _quilt_project(
        fragments, tmp_path / "project_varied_second", varied_settings, overrides={"frag_resolution": 16}
    )
    second_image = _find_one(second_project, "Blended-From-*.png")

    with Image.open(second_image) as image:
        second_array = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)

    assert numpy.array_equal(varied_array, second_array)


def test_guide_pixel_scale_is_independent_of_output_resolution(tmp_path):
    """Test arbitrary output sizes at a fixed guide pixel scale and comparison output."""
    fragments = tmp_path / "fragments"
    _write_fragments(fragments, 32, 16, 37)
    guide = numpy.zeros((24, 30, 3), dtype=numpy.uint8)
    guide[:, :, 0] = numpy.linspace(70, 180, 30, dtype=numpy.float32)[None, :]
    guide[:, :, 1] = 120
    guide[:, :, 2] = numpy.linspace(170, 70, 24, dtype=numpy.float32)[:, None]
    guide_path = tmp_path / "guide.png"
    Image.fromarray(guide, mode="RGB").save(guide_path)
    settings = {
        "enabled": True,
        "output_width": 320,
        "output_height": 192,
        "overlap": 8,
        "candidate_count": 32,
        "shortlist_count": 4,
        "top_k": 2,
        "usage_weight": 0.02,
        "save_preview": True,
        "preview_max_side": 64,
        "save_comparison": True,
        "comparison_max_side": 128,
        "guide": {
            "enabled": True,
            "image_path": "../guide.png",
            "structure_weight": 1.0,
            "patch_grid": 8,
            "max_guide_side": 16,
            "layout_variation": {"enabled": True, "amplitude": 0.1, "wavelength": 0.5},
        },
    }
    project = _quilt_project(fragments, tmp_path / "project", settings, overrides={"frag_resolution": 16})
    image_path = _find_one(project, "Blended-From-*.png")
    preview_path = _find_one(project, "Preview-From-*.png")
    comparison_path = _find_one(project, "Comparison-From-*.png")
    report_path = _find_one(project, "Quilt-Report-*.json")
    assert image_path is not None
    assert preview_path is not None
    assert comparison_path is not None
    assert report_path is not None

    with Image.open(image_path) as image:
        assert image.size == (320, 192)
    with Image.open(preview_path) as image:
        preview_width, preview_height = image.size
        assert max(preview_width, preview_height) <= 64
    with Image.open(comparison_path) as image:
        comparison_width, comparison_height = image.size
        assert comparison_height > preview_height
        assert comparison_height < 192
        assert comparison_width > preview_width
        assert comparison_width < 320
        assert max(comparison_width, comparison_height) < max(320, 192)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["guide"]["width"] == 30
    assert report["guide"]["height"] == 24
    assert report["guide"]["sampling_mode"] == "periodic_mosaic"
    assert report["comparison_size"] == {"width": 107, "height": 64}
    assert report["comparison_image"].startswith("Comparison-From-")


def test_full_frame_guide_avoids_periodic_tiling(tmp_path):
    """Test direct sampling when the guide covers the full synthesized canvas."""
    fragments = tmp_path / "fragments"
    _write_fragments(fragments, 32, 16, 41)
    guide = numpy.zeros((32, 48, 3), dtype=numpy.uint8)
    guide[:, :24, 0] = 80
    guide[:, 24:, 0] = 170
    guide[:16, :, 1] = 90
    guide[16:, :, 1] = 170
    guide[:, :, 2] = 120
    guide_path = tmp_path / "guide_full.png"
    Image.fromarray(guide, mode="RGB").save(guide_path)
    settings = {
        "enabled": True,
        "output_width": 48,
        "output_height": 32,
        "overlap": 8,
        "candidate_count": 32,
        "shortlist_count": 4,
        "top_k": 2,
        "usage_weight": 0.02,
        "save_preview": True,
        "preview_max_side": 48,
        "save_comparison": True,
        "comparison_max_side": 64,
        "guide": {
            "enabled": True,
            "image_path": "../guide_full.png",
            "structure_weight": 1.0,
            "patch_grid": 8,
            "layout_variation": {"enabled": False},
        },
    }
    project = _quilt_project(fragments, tmp_path / "project", settings, overrides={"frag_resolution": 16})
    report_path = _find_one(project, "Quilt-Report-*.json")
    comparison_path = _find_one(project, "Comparison-From-*.png")
    assert report_path is not None
    assert comparison_path is not None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["guide"]["sampling_mode"] == "full_frame"
    assert report["guide"]["periodic_mosaic_width"] == 48
    assert report["guide"]["periodic_mosaic_height"] == 32

    with Image.open(comparison_path) as image:
        comparison = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)

    panel_width = comparison.shape[1] // 2
    generated_panel = comparison[:, :panel_width]
    guide_panel = comparison[:, panel_width:]
    generated_mean = generated_panel.reshape(-1, 3).mean(axis=0)
    guide_mean = guide_panel.reshape(-1, 3).mean(axis=0)
    assert numpy.allclose(generated_mean, guide_mean, atol=25.0)
    left_brightness = float(guide_panel[:, : panel_width // 2, 0].mean())
    right_brightness = float(guide_panel[:, panel_width // 2 :, 0].mean())
    assert right_brightness - left_brightness > 60.0


def test_guide_pixel_scale_supports_coarse_guide(tmp_path):
    """Test that an integer guide pixel scale uses a coarse guide directly."""
    fragments = tmp_path / "fragments"
    _write_fragments(fragments, 32, 16, 53)
    coarse = numpy.zeros((16, 16, 3), dtype=numpy.uint8)
    coarse[:, :8, 0] = 70
    coarse[:, 8:, 0] = 190
    coarse[:, :, 1] = 120
    coarse[:, :, 2] = numpy.linspace(60, 180, 16, dtype=numpy.float32)[None, :]
    guide_path = tmp_path / "coarse_guide.png"
    Image.fromarray(coarse, mode="RGB").save(guide_path)
    settings = {
        "enabled": True,
        "output_width": 32,
        "output_height": 32,
        "overlap": 8,
        "candidate_count": 32,
        "shortlist_count": 4,
        "top_k": 2,
        "usage_weight": 0.02,
        "save_preview": False,
        "save_comparison": False,
        "guide": {
            "enabled": True,
            "image_path": "../coarse_guide.png",
            "pixel_scale": 2,
            "structure_weight": 1.0,
            "patch_grid": 4,
            "layout_variation": {"enabled": False},
        },
    }
    project = _quilt_project(fragments, tmp_path / "project", settings, overrides={"frag_resolution": 16})
    report_path = _find_one(project, "Quilt-Report-*.json")
    image_path = _find_one(project, "Blended-From-*.png")
    assert report_path is not None
    assert image_path is not None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["guide"]["pixel_scale"] == 2.0
    assert report["guide"]["width"] == 16
    assert report["guide"]["height"] == 16
    assert report["output_size"] == {"width": 32, "height": 32}
    with Image.open(image_path) as image:
        output = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)
    left_brightness = float(output[:, :16, 0].mean())
    right_brightness = float(output[:, 16:, 0].mean())
    assert right_brightness - left_brightness > 50.0


def test_hierarchical_assembly_runs_multiple_levels(tmp_path):
    """Test that hierarchical assembly expands a base guide through quilt levels."""
    base_folder = tmp_path / "base"
    _write_fragments(base_folder, 8, 8, 61)
    level_one_folder = tmp_path / "level_one"
    level_two_folder = tmp_path / "level_two"
    _write_fragments(level_one_folder, 16, 16, 62)
    _write_fragments(level_two_folder, 16, 16, 63)
    project = tmp_path / "project"
    project.mkdir(parents=True)
    config = _load_default_config()
    config["manual_seed"] = 20261230
    config["frag_resolution"] = 16
    config["quilt_assembly"].update(
        {
            "enabled": False,
            "overlap": 8,
            "candidate_count": 32,
            "shortlist_count": 4,
            "top_k": 2,
            "save_preview": False,
            "save_comparison": False,
            "guide": {
                "enabled": True,
                "image_path": None,
                "structure_weight": 1.0,
                "seam_weight": 1.0,
                "patch_grid": 4,
                "pixel_scale": 1,
                "layout_variation": {"enabled": False},
            },
        }
    )
    config["hierarchical_assembly"] = {
        "enabled": True,
        "output_size": 128,
        "image_count": 1,
        "block_size": 4,
        "base_size": 8,
        "base_pool_path": str(base_folder),
        "base_images": [],
        "levels": [
            {"downscale": 4, "fragments_path": str(level_one_folder)},
            {"downscale": 1, "fragments_path": str(level_two_folder)},
        ],
        "keep_intermediate": True,
    }
    (project / "blenders_config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")
    _run_blender(level_two_folder, project)
    final_images = sorted(project.glob("Blended-From-*.png"))
    assert len(final_images) == 1
    with Image.open(final_images[0]) as image:
        assert image.size == (128, 128)
    reports = sorted(project.glob("Hierarchical-Report-*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["output_size"] == {"width": 128, "height": 128}
    assert report["image_count"] == 1
    assert len(report["runs"]) == 1
    assert len(report["runs"][0]["levels"]) == 2
    level_images = sorted((project / ".hierarchical-work" / "run-01" / "level-01").glob("Blended-*.png"))
    assert len(level_images) == 1


def test_hierarchical_assembly_blends_external_guide(tmp_path):
    """Test that an external guide changes the hierarchical base guide."""
    base_folder = tmp_path / "base"
    _write_fragments(base_folder, 8, 16, 71)
    level_folder = tmp_path / "level"
    _write_fragments(level_folder, 16, 16, 72)
    external_array = numpy.zeros((64, 64, 3), dtype=numpy.uint8)
    external_array[:, :32, 0] = 70
    external_array[:, 32:, 0] = 200
    external_array[:, :, 1] = 130
    external_array[:, :, 2] = 60
    external_path = tmp_path / "external.png"
    Image.fromarray(external_array, mode="RGB").save(external_path)

    def run_project(project_name, external_guide, appearance_guide=False):
        """Run a small hierarchy project and return its output array and report."""
        project = tmp_path / project_name
        project.mkdir(parents=True)
        config = _load_default_config()
        config["manual_seed"] = 20261231
        config["frag_resolution"] = 16
        config["quilt_assembly"].update(
            {
                "enabled": False,
                "overlap": 8,
                "candidate_count": 32,
                "shortlist_count": 4,
                "top_k": 2,
                "save_preview": False,
                "save_comparison": False,
                "guide": {
                    "enabled": True,
                    "image_path": None,
                    "structure_weight": 1.0,
                    "seam_weight": 1.0,
                    "patch_grid": 4,
                    "pixel_scale": 1,
                    "layout_variation": {"enabled": False},
                },
                "appearance": {
                    "normalize_fragments": False,
                    "covariance_match": False,
                    "target_mean": None,
                    "target_std": None,
                    "reference_image": None,
                },
            }
        )
        config["hierarchical_assembly"] = {
            "enabled": True,
            "output_size": 64,
            "image_count": 1,
            "block_size": 4,
            "base_size": 16,
            "base_pool_path": str(base_folder),
            "base_images": [],
            "external_guide_path": str(external_path) if external_guide else None,
            "external_guide_weight": 1.0,
            "appearance_guide_path": str(external_path) if appearance_guide else None,
            "appearance_guide_strength": 1.0,
            "appearance_guide_low_resolution": 64,
            "appearance_guide_detail_gain": 1.0,
            "levels": [{"downscale": 1, "fragments_path": str(level_folder)}],
            "keep_intermediate": True,
        }
        (project / "blenders_config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")
        _run_blender(level_folder, project)
        image_path = _find_one(project, "Blended-From-*.png")
        report_path = _find_one(project, "Hierarchical-Report-*.json")
        with Image.open(image_path) as image:
            output = numpy.asarray(image.convert("RGB"), dtype=numpy.float32)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return output, report

    base_output, base_report = run_project("project_base", False)
    guide_output, guide_report = run_project("project_guide", True)
    assert not numpy.array_equal(base_output, guide_output)
    assert base_output.shape == guide_output.shape == (64, 64, 3)
    assert guide_report["settings"]["external_guide_path"] == str(external_path)
    assert base_report["settings"]["external_guide_path"] is None
    guide_path = tmp_path / "project_guide" / ".hierarchical-work" / "run-01" / "level-00-guide.png"
    with Image.open(guide_path) as guide_image:
        guide_array = numpy.asarray(guide_image.convert("RGB"), dtype=numpy.float32)
    assert guide_array.shape == (16, 16, 3)
    assert guide_array[:, :8, 0].mean() < guide_array[:, 8:, 0].mean() - 60.0

    fused_output, fused_report = run_project("project_fused", True, True)
    assert fused_output.shape == (64, 64, 3)
    assert fused_report["settings"]["appearance_guide_path"] == str(external_path)
    assert fused_output[:, :32, 0].mean() < fused_output[:, 32:, 0].mean() - 60.0
