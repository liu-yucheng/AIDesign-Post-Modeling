"""Guide aware fragment quilting assembly."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import datetime
import json
import math
import pathlib
import time

import numpy
from PIL import Image as pil_image

from aid_post.libs import png_stream

_Image = pil_image
_LUMINANCE_WEIGHTS = numpy.array([0.299, 0.587, 0.114], dtype=numpy.float32)
"""Luminance weights for red, green, and blue channels."""

_GRAY_LEVEL_SQUARED = 255.0 * 255.0
"""Square of the maximum 8-bit gray level."""

_SEAM_COST_SCALE = 100.0
"""Scale factor that brings gray level errors to the blend cost range."""

_STRUCTURE_COST_SCALE = 10.0
"""Divisor that balances the structure cost against the seam cost."""

_USAGE_PENALTY_SCALE = 1.0
"""Scale factor for the fragment view usage penalty in the exact stage."""

_VEIN_COST_SCALE = 10.0
"""Scale factor that brings normalized gradient differences to the seam cost range."""

_CUT_GRADIENT_SCALE = 10.0
"""Scale factor that brings gradient magnitude to the seam cut cost range."""


def _box_blur(array, radius):
    """Blur an array with two separable box filters along the image axes.

    Args:
        array: float array with image axes at positions -3 width and -2 height,
            or a float array with height and width axes at positions -2 and -1.
        radius: positive integer blur radius in pixels.

    Returns:
        Blurred float32 array with the same shape as the input array.
    """
    radius = int(radius)
    result = numpy.asarray(array, dtype=numpy.float32)

    if radius <= 0:
        return result.astype(numpy.float32, copy=True)

    window_factor = 1.0 / float(2 * radius + 1)

    if result.ndim >= 3:
        image_axes = (result.ndim - 3, result.ndim - 2)
    else:
        image_axes = (result.ndim - 2, result.ndim - 1)

    for axis in image_axes:
        values = numpy.ascontiguousarray(numpy.moveaxis(result, axis, 0))
        length = values.shape[0]
        tail_shape = values.shape[1:]
        padded = numpy.empty((length + 2 * radius,) + tail_shape, dtype=numpy.float32)
        padded[:radius] = values[0]
        padded[radius : radius + length] = values
        padded[radius + length :] = values[-1]
        cumulative = numpy.zeros((length + 2 * radius + 1,) + tail_shape, dtype=numpy.float32)
        numpy.cumsum(padded, axis=0, dtype=numpy.float32, out=cumulative[1:])
        summed = cumulative[2 * radius + 1 : 2 * radius + 1 + length] - cumulative[:length]
        blurred = numpy.ascontiguousarray(summed * window_factor)
        result = numpy.moveaxis(blurred, 0, axis)

    return result.astype(numpy.float32, copy=False)


def _luminance_gradients(image):
    """Return the luminance gradient along the row and column axes.

    Args:
        image: float array with channels at the last axis and image axes at -3 and -2.

    Returns:
        Tuple of row gradient and column gradient arrays without the channel axis.
    """
    luminance = numpy.tensordot(image, _LUMINANCE_WEIGHTS, axes=([-1], [0]))
    row_gradient = numpy.gradient(luminance, axis=-2)
    column_gradient = numpy.gradient(luminance, axis=-1)
    return row_gradient.astype(numpy.float32), column_gradient.astype(numpy.float32)


def _gradient_magnitude(image):
    """Return the luminance gradient magnitude of an RGB array.

    Args:
        image: float array with channels at the last axis.

    Returns:
        Non-negative gradient magnitude array without the channel axis.
    """
    row_gradient, column_gradient = _luminance_gradients(image)
    return numpy.abs(row_gradient) + numpy.abs(column_gradient)


def _covariance_factor(covariance):
    """Return a lower triangular factor for a regularized color covariance.

    The function factorizes a symmetric covariance matrix after scaling up channels that have
    variance below one and adding a small diagonal ridge so that the matrix is positive definite.

    Args:
        covariance: symmetric 3 by 3 covariance array.

    Returns:
        Lower triangular factor array with shape (3, 3).
    """
    matrix = numpy.asarray(covariance, dtype=numpy.float64)
    matrix = 0.5 * (matrix + matrix.T)
    diagonal = numpy.diag(matrix).copy()
    scales = numpy.ones(3, dtype=numpy.float64)

    for channel in range(3):
        if diagonal[channel] < 1.0:
            scales[channel] = 1.0 / math.sqrt(max(float(diagonal[channel]), 1e-6))

    matrix = matrix * scales[:, None] * scales[None, :]
    matrix = matrix + numpy.eye(3, dtype=numpy.float64) * 1e-3

    try:
        factor = numpy.linalg.cholesky(matrix)
    except numpy.linalg.LinAlgError:
        matrix = matrix + numpy.eye(3, dtype=numpy.float64) * 1e-2
        factor = numpy.linalg.cholesky(matrix)

    return factor.astype(numpy.float32)


def _color_transfer_transform(tile, target_covariance):
    """Compute a linear color transform from a normalized tile to a target covariance.

    Args:
        tile: normalized float array with shape (height, width, 3).
        target_covariance: symmetric 3 by 3 target covariance array.

    Returns:
        Linear transform array with shape (3, 3) that maps row color vectors to the target covariance.
    """
    flattened = numpy.asarray(tile, dtype=numpy.float64).reshape(-1, 3)
    flattened = flattened - flattened.mean(axis=0, keepdims=True)
    source_covariance = (flattened.T @ flattened) / float(max(flattened.shape[0], 1))
    source_factor = _covariance_factor(source_covariance).astype(numpy.float64)
    target_factor = _covariance_factor(target_covariance).astype(numpy.float64)
    transform = numpy.linalg.solve(source_factor.T, target_factor.T)
    return transform.astype(numpy.float32)


def _apply_transform(array, rotation_count, flip):
    """Apply a dihedral symmetry transform to image data.

    Args:
        array: array with image axes at positions -3 width and -2 height.
        rotation_count: number of counterclockwise quarter turns.
        flip: whether to flip the result horizontally.

    Returns:
        Transformed array copy.
    """
    result = numpy.rot90(array, rotation_count, axes=(-3, -2))

    if flip:
        result = numpy.flip(result, axis=-2)

    return result


def _vertical_cut(error):
    """Find a minimum error top to bottom cut path in an overlap strip.

    Args:
        error: error array with shape (height, width).

    Returns:
        Cut column index for each row.
    """
    height, width = error.shape
    accumulated = numpy.empty_like(error)
    accumulated[0] = error[0]

    for row in range(1, height):
        previous = accumulated[row - 1]
        best = previous.copy()
        best[1:] = numpy.minimum(best[1:], previous[:-1])
        best[:-1] = numpy.minimum(best[:-1], previous[1:])
        accumulated[row] = error[row] + best

    cut = numpy.empty(height, dtype=numpy.int32)
    cut[-1] = int(numpy.argmin(accumulated[-1]))

    for row in range(height - 2, -1, -1):
        column = int(cut[row + 1])
        lower = max(0, column - 1)
        upper = min(width, column + 2)
        cut[row] = lower + int(numpy.argmin(accumulated[row, lower:upper]))

    return cut


def _smooth_mask(mask):
    """Smooth a boolean mask with one three by three box filter.

    Args:
        mask: boolean array with shape (height, width).

    Returns:
        Float mask with values from 0 to 1.
    """
    values = mask.astype(numpy.float32)
    padded = numpy.pad(values, 1, mode="edge")
    total = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    return total / 9.0


class _PreviewAccumulator:
    """Accumulate a downsampled preview image during streaming output."""

    def __init__(self, output_width, output_height, maximum_side):
        """Initialize the preview accumulator.

        Args:
            output_width: output image width in pixels.
            output_height: output image height in pixels.
            maximum_side: maximum preview side length in pixels.
        """
        self._output_width = int(output_width)
        self._output_height = int(output_height)
        self._scale = max(1, int(math.ceil(max(output_width, output_height) / float(maximum_side))))
        self._preview_width = int(math.ceil(self._output_width / float(self._scale)))
        self._preview_height = int(math.ceil(self._output_height / float(self._scale)))
        shape = (self._preview_height, self._preview_width, 3)
        self._sums = numpy.zeros(shape, dtype=numpy.float64)

    def add_rows(self, start_row, rows):
        """Add output rows to the preview sums.

        Args:
            start_row: output row index of the first row.
            rows: array with shape (row_count, output_width, 3).
        """
        row_count = int(rows.shape[0])
        scale = self._scale
        preview_width = self._preview_width
        padded_width = preview_width * scale

        if padded_width == rows.shape[1]:
            padded = rows.astype(numpy.float32)
        else:
            padded = numpy.zeros((row_count, padded_width, 3), dtype=numpy.float32)
            padded[:, : rows.shape[1], :] = rows

        column_sums = padded.reshape(row_count, preview_width, scale, 3).sum(axis=2)
        preview_rows = (int(start_row) + numpy.arange(row_count)) // scale
        numpy.add.at(self._sums, preview_rows, column_sums)

    def get_array(self):
        """Return the final preview image array.

        Returns:
            Array with shape (preview_height, preview_width, 3) and type uint8.
        """
        scale = self._scale
        x_positions = numpy.arange(self._preview_width) * scale
        y_positions = numpy.arange(self._preview_height) * scale
        x_counts = numpy.minimum(scale, self._output_width - x_positions)
        y_counts = numpy.minimum(scale, self._output_height - y_positions)
        counts = y_counts[:, None, None] * x_counts[None, :, None]
        preview = self._sums / counts
        result = numpy.clip(numpy.rint(preview), 0, 255).astype(numpy.uint8)
        return result


class QuiltAssembler:
    """Assemble fragments into a very large texture image.

    The assembler normalizes each fragment to a unit contrast pattern.
    It then places fragments on a grid with overlap and selects candidates
    by seam match and optional guide structure match.
    The compositor joins neighboring fragments with minimum error cuts.
    Each tile receives the local color statistics of the guide block or
    of the configured target statistics.
    The output is streamed to a Portable Network Graphics file directly
    so that very large canvases use little memory.
    """

    def __init__(self, config, frag_locations, fragments_name, project_path, seed, logln):
        """Initialize the quilt assembler.

        Args:
            config: verified blenders configuration dictionary.
            frag_locations: list of fragment image file locations.
            fragments_name: fragment folder name for output names.
            project_path: blend project folder path for output files.
            seed: random seed integer.
            logln: logging function that takes a line.
        """
        self._config = config
        self._settings = config["quilt_assembly"]
        self._frag_locations = list(frag_locations)
        self._fragments_name = str(fragments_name)
        self._project_path = str(project_path)
        self._logln = logln
        self._seed = int(seed)
        self._tile_size = None
        self._overlap = None
        self._step = None
        self._x_count = None
        self._y_count = None
        self._canvas_width = None
        self._canvas_height = None
        self._output_width = None
        self._output_height = None
        self._crop_x = None
        self._crop_y = None
        self._transforms = []
        self._view_transform = None
        self._view_fragment = None
        self._pool = None
        self._pool_mean = None
        self._pool_std = None
        self._global_mean = None
        self._global_std = None
        self._normalize_fragments = True
        self._guide_enabled = False
        self._guide_array = None
        self._guide_integral = None
        self._guide_width = None
        self._guide_height = None
        self._guide_original_width = None
        self._guide_original_height = None
        self._guide_original_array = None
        self._guide_period_x = None
        self._guide_period_y = None
        self._guide_scale_x = None
        self._guide_scale_y = None
        self._guide_pixel_scale = 1
        self._guide_pad_x = 0
        self._guide_pad_y = 0
        self._guide_direct = False
        self._guide_sampling_mode = "periodic_mosaic"
        self._guide_descriptor = None
        self._guide_x_low = []
        self._guide_x_high = []
        self._guide_x_fraction = []
        self._guide_x_bounds = []
        self._guide_y_low = []
        self._guide_y_high = []
        self._guide_y_fraction = []
        self._guide_y_bounds = []
        self._layout_variation_enabled = False
        self._layout_warp_x = None
        self._layout_warp_y = None
        self._guide_weight = 1.0
        self._seam_weight = 1.0
        self._seam_grid = 4
        self._guide_grid = 16
        self._left_descriptor = None
        self._left_norm = None
        self._top_descriptor = None
        self._top_norm = None
        self._patch_descriptor = None
        self._patch_norm = None
        self._descriptor_left_size = 0
        self._descriptor_top_size = 0
        self._descriptor_patch_size = 0
        self._usage = None
        self._random = None
        self._prepared = False

    def _log(self, message):
        """Log one line of progress.

        Args:
            message: text to log.
        """
        self._logln(str(message), 1)

    def _resolve_path(self, location):
        """Resolve an input image path against the project folder.

        Args:
            location: absolute or relative path string.

        Returns:
            Resolved path or None when the path is empty.
        """
        if not location:
            return None

        candidate = pathlib.Path(str(location))

        if candidate.is_file():
            return candidate

        if not candidate.is_absolute():
            candidate = pathlib.Path(self._project_path) / candidate

            if candidate.is_file():
                return candidate

        return None

    def _prepare_layout(self):
        """Compute the tile grid, output size, and crop offsets."""
        settings = self._settings
        tile_size = int(self._config["frag_resolution"])

        if tile_size % 2 != 0:
            tile_size += 1

        overlap = int(settings["overlap"])
        maximum_overlap = tile_size // 2
        overlap = max(0, min(overlap, maximum_overlap))

        if overlap > 0:
            overlap = max(4, overlap - overlap % 4)

        step = tile_size - overlap
        output_width = int(settings["output_width"])
        output_height = int(settings["output_height"])

        if output_width > 0:
            x_count = max(1, int(math.ceil((output_width - overlap) / float(step))))
        else:
            x_count = int(self._config["x_frag_count"])

        if output_height > 0:
            y_count = max(1, int(math.ceil((output_height - overlap) / float(step))))
        else:
            y_count = int(self._config["y_frag_count"])

        canvas_width = x_count * step + overlap
        canvas_height = y_count * step + overlap

        if output_width <= 0:
            output_width = canvas_width

        if output_height <= 0:
            output_height = canvas_height

        self._tile_size = tile_size
        self._overlap = overlap
        self._step = step
        self._x_count = x_count
        self._y_count = y_count
        self._canvas_width = canvas_width
        self._canvas_height = canvas_height
        self._output_width = output_width
        self._output_height = output_height
        self._crop_x = (canvas_width - output_width) // 2
        self._crop_y = (canvas_height - output_height) // 2

        info = (
            f"Quilt layout:  Tile: {tile_size}  Overlap: {overlap}  Step: {step}\n"
            f"  Grid:  X: {x_count}  Y: {y_count}  Total tiles: {x_count * y_count}\n"
            f"  Canvas:  Width: {canvas_width}  Height: {canvas_height}\n"
            f"  Output:  Width: {output_width}  Height: {output_height}"
        )
        self._log(info)

        self._random = numpy.random.default_rng(self._seed % (2**32))

    def _load_pool(self):
        """Load fragment images into a normalized float array."""
        tile_size = self._tile_size
        locations = self._frag_locations

        if len(locations) <= 0:
            raise ValueError("Quilt assembly needs at least one fragment image")

        raw_pool = numpy.empty((len(locations), tile_size, tile_size, 3), dtype=numpy.float32)
        target_size = (tile_size, tile_size)

        for index, location in enumerate(locations):
            with _Image.open(location) as image:
                converted = image.convert("RGB")

                if converted.size != target_size:
                    converted = converted.resize(target_size, resample=_Image.LANCZOS)

                raw_pool[index] = numpy.asarray(converted, dtype=numpy.float32)

        pool_mean = raw_pool.mean(axis=(0, 1, 2), dtype=numpy.float64).astype(numpy.float32)
        pool_std = raw_pool.std(axis=(0, 1, 2), dtype=numpy.float64).astype(numpy.float32)
        pool_std = numpy.maximum(pool_std, 1.0)
        self._pool_mean = pool_mean
        self._pool_std = pool_std

        normalize_fragments = bool(self._settings["appearance"]["normalize_fragments"])
        self._normalize_fragments = normalize_fragments

        if normalize_fragments:
            channel_mean = raw_pool.mean(axis=(1, 2), keepdims=True)
            channel_std = raw_pool.std(axis=(1, 2), keepdims=True)
            channel_std = numpy.maximum(channel_std, 1.0)
            normalized_pool = (raw_pool - channel_mean) / channel_std
        else:
            normalized_pool = (raw_pool - pool_mean) / pool_std

        self._pool = normalized_pool.astype(numpy.float16)
        self._log(
            f"Loaded quilt fragment pool:  Count: {len(locations)}  Tile: {tile_size}\n"
            f"  Pool mean: {pool_mean.tolist()}\n"
            f"  Pool standard deviation: {pool_std.tolist()}\n"
            f"  Per fragment normalization: {normalize_fragments}"
        )

    def _load_reference_statistics(self, location):
        """Compute channel mean and standard deviation of a reference image.

        Args:
            location: reference image file location.

        Returns:
            Tuple of mean and standard deviation arrays.
        """
        with _Image.open(location) as image:
            converted = image.convert("RGB")
            maximum_side = 2048

            if max(converted.size) > maximum_side:
                converted.thumbnail((maximum_side, maximum_side), resample=_Image.LANCZOS)

            array = numpy.asarray(converted, dtype=numpy.float32)

        mean = array.mean(axis=(0, 1), dtype=numpy.float64).astype(numpy.float32)
        standard = array.std(axis=(0, 1), dtype=numpy.float64).astype(numpy.float32)
        standard = numpy.maximum(standard, 1.0)
        return mean, standard

    @staticmethod
    def _verify_statistic(value, fallback):
        """Verify one optional three channel statistic value.

        Args:
            value: list of three numbers or None.
            fallback: fallback array.

        Returns:
            Array of three float values.
        """
        if value is None:
            return fallback.astype(numpy.float32)

        array = numpy.asarray(value, dtype=numpy.float32)

        if array.size != 3:
            array = fallback.astype(numpy.float32)
        else:
            array = array.reshape(3)

        return array

    def _prepare_appearance(self):
        """Resolve global appearance target statistics."""
        appearance = self._settings["appearance"]
        target_mean = None
        target_std = None
        reference_image = appearance["reference_image"]

        if reference_image:
            reference_path = self._resolve_path(reference_image)

            if reference_path is not None:
                target_mean, target_std = self._load_reference_statistics(reference_path)
                self._log(f"Appearance reference image: {reference_path}")
            else:
                self._log(f"Warning: appearance reference image not found: {reference_image}")

        if target_mean is None:
            target_mean = self._verify_statistic(appearance["target_mean"], self._pool_mean)

        if target_std is None:
            target_std = self._verify_statistic(appearance["target_std"], self._pool_std)

        target_std = numpy.maximum(target_std, 1.0)
        self._global_mean = target_mean
        self._global_std = target_std
        self._log(
            f"Global appearance target:  Mean: {target_mean.tolist()}  Standard deviation: {target_std.tolist()}"
        )

    @staticmethod
    def _build_mosaic(array):
        """Build a seamless mirrored two by two periodic mosaic of an image array.

        Args:
            array: float array with shape (height, width, 3).

        Returns:
            Mirrored mosaic array with shape (2 * height, 2 * width, 3).
        """
        vertical_flip = numpy.flip(array, axis=0)
        horizontal_flip = numpy.flip(array, axis=1)
        both_flip = numpy.flip(vertical_flip, axis=1)
        top = numpy.concatenate([array, horizontal_flip], axis=1)
        bottom = numpy.concatenate([vertical_flip, both_flip], axis=1)
        return numpy.concatenate([top, bottom], axis=0)

    @staticmethod
    def _build_guide_integral(array):
        """Build a nine channel integral image for guide block statistics.

        Args:
            array: float array with shape (height, width, 3).

        Returns:
            Integral array with shape (height + 1, width + 1, 9) and type float64.
        """
        height, width = int(array.shape[0]), int(array.shape[1])
        values = array.reshape(-1, 3).astype(numpy.float64)
        cross_products = numpy.stack(
            [values[:, 0] * values[:, 1], values[:, 0] * values[:, 2], values[:, 1] * values[:, 2]],
            axis=1,
        )
        stacked = numpy.concatenate([values, values * values, cross_products], axis=1)
        stacked = stacked.reshape(height, width, 9)
        integral = numpy.zeros((height + 1, width + 1, 9), dtype=numpy.float64)
        integral[1:, 1:] = stacked.cumsum(axis=0).cumsum(axis=1)
        return integral

    def _prepare_guide(self):
        """Load the optional guide image and prepare its sampling tables.

        A guide that covers the full canvas is sampled directly without repetition or mirroring.
        A smaller guide is extended with a seamless mirrored periodic mosaic.
        """
        guide_settings = self._settings["guide"]
        self._guide_weight = float(guide_settings["structure_weight"])
        self._seam_weight = float(guide_settings["seam_weight"])
        self._guide_grid = int(guide_settings["patch_grid"])
        self._seam_grid = 4
        self._guide_pixel_scale = max(1, int(guide_settings.get("pixel_scale", 1)))

        if not guide_settings["enabled"]:
            self._guide_enabled = False
            self._log("Quilt guide: disabled")
            return

        image_path = guide_settings["image_path"]
        resolved_path = self._resolve_path(image_path)

        if resolved_path is None:
            self._guide_enabled = False
            self._log(f"Warning: quilt guide image not found: {image_path}")
            return

        with _Image.open(str(resolved_path)) as image:
            converted = image.convert("RGB")
            array = numpy.asarray(converted, dtype=numpy.uint8)

        guide_height, guide_width = int(array.shape[0]), int(array.shape[1])
        guide_pixel_scale = self._guide_pixel_scale
        direct = (
            guide_width * guide_pixel_scale >= self._canvas_width
            and guide_height * guide_pixel_scale >= self._canvas_height
        )

        if not direct and guide_pixel_scale > 1:
            raise ValueError("guide pixel_scale greater than one requires a guide that covers the full canvas")

        if direct:
            # Keep a full canvas guide in its compact byte form to bound memory use.
            self._guide_array = array
            self._guide_integral = None
            self._guide_period_x = guide_width
            self._guide_period_y = guide_height
            self._guide_width = guide_width
            self._guide_height = guide_height
            self._guide_direct = True
            self._guide_sampling_mode = "full_frame"
        else:
            float_array = array.astype(numpy.float32)
            mosaic = self._build_mosaic(float_array)
            integral = self._build_guide_integral(mosaic)
            period_y, period_x = int(mosaic.shape[0]), int(mosaic.shape[1])
            self._guide_array = mosaic
            self._guide_integral = integral
            self._guide_period_x = period_x
            self._guide_period_y = period_y
            self._guide_width = period_x
            self._guide_height = period_y
            self._guide_direct = False
            self._guide_sampling_mode = "periodic_mosaic"

        self._guide_original_width = guide_width
        self._guide_original_height = guide_height
        self._guide_original_array = array
        self._guide_scale_x = float(guide_pixel_scale)
        self._guide_scale_y = float(guide_pixel_scale)
        self._guide_pad_x = 0
        self._guide_pad_y = 0
        self._guide_enabled = True

        # The patch grid must divide the tile size for exact block averaging.
        grid = self._guide_grid

        while grid > 1 and self._tile_size % grid != 0:
            grid -= 1

        self._guide_grid = grid
        self._prepare_guide_tables()
        self._prepare_layout_variation()

        if direct:
            field_info = f"  Sampling mode: full_frame  Direct guide: {guide_width} x {guide_height}\n"
        else:
            field_info = (
                f"  Sampling mode: periodic_mosaic  Periodic mosaic: {self._guide_period_x} x {self._guide_period_y}\n"
            )

        info = (
            f"Quilt guide:  Image: {image_path}  Width: {guide_width}  Height: {guide_height}\n"
            f"  Pixel scale: 1 guide pixel = {guide_pixel_scale} synthesized pixels\n"
            f"{field_info}"
            f"  Structure weight: {self._guide_weight}  Seam weight: {self._seam_weight}\n"
            f"  Patch grid: {grid}  Seam grid: {self._seam_grid}"
        )
        self._log(info)

    def _prepare_descriptors(self):
        """Build transform views and coarse descriptors for fast matching."""
        pool = self._pool
        count = int(pool.shape[0])
        tile_size = self._tile_size
        overlap = self._overlap

        settings = self._settings
        allow_flipping = bool(settings["allow_flipping"])
        allow_rotating = bool(settings["allow_rotating"])
        rotation_counts = [0, 1, 2, 3] if allow_rotating else [0]
        flip_values = [False, True] if allow_flipping else [False]
        transforms = []

        for flip in flip_values:
            for rotation in rotation_counts:
                transforms.append((int(rotation), bool(flip)))

        self._transforms = transforms
        transform_count = len(transforms)
        view_transform = numpy.repeat(numpy.arange(transform_count, dtype=numpy.int32), count)
        view_fragment = numpy.tile(numpy.arange(count, dtype=numpy.int32), transform_count)
        self._view_transform = view_transform
        self._view_fragment = view_fragment
        view_count = int(view_transform.shape[0])
        self._usage = numpy.zeros(view_count, dtype=numpy.int32)

        seam_grid = self._seam_grid
        seam_overlap = overlap // seam_grid
        seam_patch = tile_size // seam_grid
        guide_grid = self._guide_grid

        while guide_grid > 1 and tile_size % guide_grid != 0:
            guide_grid -= 1

        self._guide_grid = guide_grid
        guide_cell = tile_size // guide_grid

        seam_factor = 1.0 / float(seam_grid * seam_grid)
        guide_factor = 1.0 / float(guide_cell * guide_cell)
        coarse_seam = pool.reshape(count, seam_patch, seam_grid, seam_patch, seam_grid, 3).sum(
            axis=(2, 4), dtype=numpy.float32
        )
        coarse_seam *= seam_factor
        coarse_patch = pool.reshape(count, guide_grid, guide_cell, guide_grid, guide_cell, 3).sum(
            axis=(2, 4), dtype=numpy.float32
        )
        coarse_patch *= guide_factor

        left_parts = []
        top_parts = []
        patch_parts = []

        for rotation, flip in transforms:
            seam_view = _apply_transform(coarse_seam, rotation, flip)
            patch_view = _apply_transform(coarse_patch, rotation, flip)

            if overlap > 0:
                left_parts.append(seam_view[:, :, :seam_overlap, :].reshape(count, -1).astype(numpy.float32))
                top_parts.append(seam_view[:, :seam_overlap, :, :].reshape(count, -1).astype(numpy.float32))

            patch_parts.append(patch_view.reshape(count, -1).astype(numpy.float32))

        if overlap > 0:
            left_descriptor = numpy.concatenate(left_parts, axis=0)
            top_descriptor = numpy.concatenate(top_parts, axis=0)
            self._left_descriptor = left_descriptor
            self._left_norm = (left_descriptor * left_descriptor).sum(axis=1)
            self._top_descriptor = top_descriptor
            self._top_norm = (top_descriptor * top_descriptor).sum(axis=1)
            self._descriptor_left_size = int(left_descriptor.shape[1])
            self._descriptor_top_size = int(top_descriptor.shape[1])

        patch_descriptor = numpy.concatenate(patch_parts, axis=0)
        self._patch_descriptor = patch_descriptor
        self._patch_norm = (patch_descriptor * patch_descriptor).sum(axis=1)
        self._descriptor_patch_size = int(patch_descriptor.shape[1])

        info = (
            f"Quilt descriptors:  Pool: {count}  Views: {view_count}  Transforms: {transform_count}\n"
            f"  Descriptor sizes:  Left: {self._descriptor_left_size}  Top: {self._descriptor_top_size}"
            f"  Patch: {self._descriptor_patch_size}"
        )
        self._log(info)

    def _prepare_guide_tables(self):
        """Precompute guide block bounds for every tile index at equal pixel scale."""
        tile_size = self._tile_size
        step = self._step
        scale = float(self._guide_pixel_scale)
        self._guide_x_low = []
        self._guide_x_high = []
        self._guide_x_fraction = []
        self._guide_x_bounds = []

        for tile_x in range(self._x_count):
            x_position = tile_x * step
            left = int(math.floor(x_position / scale))
            right = int(math.ceil((x_position + tile_size) / scale))
            self._guide_x_bounds.append((left, right))

        self._guide_y_low = []
        self._guide_y_high = []
        self._guide_y_fraction = []
        self._guide_y_bounds = []

        for tile_y in range(self._y_count):
            y_position = tile_y * step
            top = int(math.floor(y_position / scale))
            bottom = int(math.ceil((y_position + tile_size) / scale))
            self._guide_y_bounds.append((top, bottom))

    def _prepare_layout_variation(self):
        """Build smooth guide displacement fields for macro layout variation.

        The displacement field is sampled at tile centers from a seeded sum of
        low frequency sine waves and a global shift.
        The guide lookup uses the displaced positions for both the local
        statistics and the local structure patch.
        """
        settings = self._settings["guide"]["layout_variation"]
        enabled = bool(settings["enabled"]) and self._guide_enabled
        self._layout_variation_enabled = enabled

        if not enabled:
            self._layout_warp_x = numpy.zeros((self._y_count, self._x_count), dtype=numpy.float64)
            self._layout_warp_y = numpy.zeros((self._y_count, self._x_count), dtype=numpy.float64)
            self._guide_pad_x = 0
            self._guide_pad_y = 0
            return

        amplitude = float(settings["amplitude"])
        wavelength = max(0.10, float(settings["wavelength"]))
        shift_x = float(settings["shift_x"])
        shift_y = float(settings["shift_y"])
        mode_count = max(1, int(settings["mode_count"]))
        seed = (int(self._seed) + int(settings["seed_offset"])) % (2**32)
        random = numpy.random.default_rng(seed)
        canvas_width = float(self._canvas_width)
        canvas_height = float(self._canvas_height)
        x_positions = (numpy.arange(self._x_count, dtype=numpy.float64) + 0.5) * self._step / canvas_width
        y_positions = (numpy.arange(self._y_count, dtype=numpy.float64) + 0.5) * self._step / canvas_height
        grid_u, grid_v = numpy.meshgrid(x_positions, y_positions)
        base_frequency = 1.0 / wavelength
        warp_fields = []

        for shift, axis_size in ((shift_x, canvas_width), (shift_y, canvas_height)):
            field = numpy.zeros_like(grid_u)
            coefficients = random.normal(size=mode_count)
            total_weight = float(numpy.abs(coefficients).sum())

            if total_weight <= 0.0:
                coefficients = numpy.ones(mode_count, dtype=numpy.float64)
                total_weight = float(mode_count)

            coefficients = coefficients / total_weight

            for mode_index in range(mode_count):
                frequency_x = random.uniform(0.55, 1.15) * base_frequency * random.choice((-1.0, 1.0))
                frequency_y = random.uniform(0.55, 1.15) * base_frequency * random.choice((-1.0, 1.0))
                phase = random.uniform(0.0, 2.0 * numpy.pi)
                wave = numpy.sin(2.0 * numpy.pi * (frequency_x * grid_u + frequency_y * grid_v) + phase)
                field += coefficients[mode_index] * wave

            displacement = (shift + amplitude * field) * float(axis_size)
            warp_fields.append(numpy.clip(displacement, -0.5 * axis_size, 0.5 * axis_size))

        self._layout_warp_x = warp_fields[0].astype(numpy.float64)
        self._layout_warp_y = warp_fields[1].astype(numpy.float64)
        max_x = float(numpy.abs(self._layout_warp_x).max())
        max_y = float(numpy.abs(self._layout_warp_y).max())
        self._guide_pad_x = 0
        self._guide_pad_y = 0
        field_name = "direct full-frame guide" if self._guide_direct else "periodic mirrored mosaic"
        info = (
            f"Guide layout variation:  Amplitude: {amplitude}  Wavelength: {wavelength}"
            f"  Shift X: {shift_x}  Shift Y: {shift_y}  Modes: {mode_count}\n"
            f"  Maximum displacement pixels:  X: {max_x:.1f}  Y: {max_y:.1f}\n"
            f"  Guide field: {field_name} at pixel scale 1.0"
        )
        self._log(info)

    def _warped_guide_origin(self, tile_x, tile_y):
        """Return the warped guide sampling origin in canvas coordinates.

        Args:
            tile_x: tile column index.
            tile_y: tile row index.

        Returns:
            Tuple of x and y canvas coordinates.
        """
        x_position = tile_x * self._step + float(self._layout_warp_x[tile_y, tile_x])
        y_position = tile_y * self._step + float(self._layout_warp_y[tile_y, tile_x])
        pad_canvas_x = float(self._guide_pad_x) / float(self._guide_scale_x)
        pad_canvas_y = float(self._guide_pad_y) / float(self._guide_scale_y)
        min_x = -pad_canvas_x
        min_y = -pad_canvas_y
        max_x = float(self._canvas_width - self._tile_size) + pad_canvas_x
        max_y = float(self._canvas_height - self._tile_size) + pad_canvas_y
        return min(max(x_position, min_x), max_x), min(max(y_position, min_y), max_y)

    def _full_frame_moments(self, left, right, top, bottom):
        """Sum guide moments over a direct guide block without wrapping.

        Args:
            left: left guide coordinate in pixels.
            right: exclusive right guide coordinate in pixels.
            top: top guide coordinate in pixels.
            bottom: exclusive bottom guide coordinate in pixels.

        Returns:
            Tuple of the nine moment totals and the covered area.
        """
        guide_width = int(self._guide_width)
        guide_height = int(self._guide_height)
        x_low = max(0, min(guide_width, int(left)))
        x_high = max(0, min(guide_width, int(right)))
        y_low = max(0, min(guide_height, int(top)))
        y_high = max(0, min(guide_height, int(bottom)))
        total = numpy.zeros(9, dtype=numpy.float64)

        if x_high <= x_low or y_high <= y_low:
            return total, 1.0

        block = self._guide_array[y_low:y_high, x_low:x_high, :]
        values = numpy.asarray(block, dtype=numpy.float64).reshape(-1, 3)
        area = float(values.shape[0])
        total[:3] = values.sum(axis=0)
        total[3:6] = (values * values).sum(axis=0)
        total[6] = float((values[:, 0] * values[:, 1]).sum())
        total[7] = float((values[:, 0] * values[:, 2]).sum())
        total[8] = float((values[:, 1] * values[:, 2]).sum())
        return total, area

    def _periodic_moments(self, left, right, top, bottom):
        """Sum guide moments over a periodic mirrored guide block.

        Args:
            left: left guide coordinate in pixels.
            right: exclusive right guide coordinate in pixels.
            top: top guide coordinate in pixels.
            bottom: exclusive bottom guide coordinate in pixels.

        Returns:
            Tuple of the nine moment totals and the covered area.
        """
        if self._guide_direct:
            return self._full_frame_moments(left, right, top, bottom)

        integral = self._guide_integral
        period_x = int(self._guide_period_x)
        period_y = int(self._guide_period_y)
        total = numpy.zeros(9, dtype=numpy.float64)
        area = 0.0
        x_start = int(left)
        right = int(right)
        top = int(top)
        bottom = int(bottom)

        while x_start < right:
            x_period = int(math.floor(x_start / float(period_x)))
            x_end = min(right, (x_period + 1) * period_x)
            x_low = x_start - x_period * period_x
            x_high = x_end - x_period * period_x
            y_start = top

            while y_start < bottom:
                y_period = int(math.floor(y_start / float(period_y)))
                y_end = min(bottom, (y_period + 1) * period_y)
                y_low = y_start - y_period * period_y
                y_high = y_end - y_period * period_y
                moment = (
                    integral[y_high, x_high]
                    - integral[y_low, x_high]
                    - integral[y_high, x_low]
                    + integral[y_low, x_low]
                )
                total += moment
                area += float((x_high - x_low) * (y_high - y_low))
                y_start = y_end

            x_start = x_end

        if area <= 0.0:
            area = 1.0

        return total, area

    def _block_statistics_from_bounds(self, left, right, top, bottom):
        """Compute guide block mean and standard deviation from the periodic guide.

        Args:
            left: left guide pixel index.
            right: exclusive right guide pixel index.
            top: top guide pixel index.
            bottom: exclusive bottom guide pixel index.

        Returns:
            Tuple of mean array and standard deviation array.
        """
        total, area = self._periodic_moments(left, right, top, bottom)
        mean = total[:3] / area
        variance = total[3:6] / area - mean * mean
        standard = numpy.sqrt(numpy.maximum(variance, 1.0))
        result_mean = mean.astype(numpy.float32)
        result_standard = numpy.maximum(standard, 1.0).astype(numpy.float32)
        return result_mean, result_standard

    def _block_covariance_from_bounds(self, left, right, top, bottom):
        """Compute the guide block three channel color covariance from the periodic guide.

        Args:
            left: left guide pixel index.
            right: exclusive right guide pixel index.
            top: top guide pixel index.
            bottom: exclusive bottom guide pixel index.

        Returns:
            Symmetric three by three covariance array with type float32.
        """
        total, area = self._periodic_moments(left, right, top, bottom)
        mean = total[:3] / area
        variance = total[3:6] / area - mean * mean
        cross_red_green = total[6] / area - mean[0] * mean[1]
        cross_red_blue = total[7] / area - mean[0] * mean[2]
        cross_green_blue = total[8] / area - mean[1] * mean[2]
        covariance = numpy.zeros((3, 3), dtype=numpy.float64)
        covariance[0, 0] = variance[0]
        covariance[1, 1] = variance[1]
        covariance[2, 2] = variance[2]
        covariance[0, 1] = cross_red_green
        covariance[1, 0] = cross_red_green
        covariance[0, 2] = cross_red_blue
        covariance[2, 0] = cross_red_blue
        covariance[1, 2] = cross_green_blue
        covariance[2, 1] = cross_green_blue
        return covariance.astype(numpy.float32)

    def _guide_block_bounds_at(self, x_position, y_position):
        """Return guide block pixel bounds at a canvas position at pixel scale one.

        Args:
            x_position: guide sampling origin x in canvas coordinates.
            y_position: guide sampling origin y in canvas coordinates.

        Returns:
            Tuple of left, right, top, and bottom guide pixel indices.
        """
        tile_size = self._tile_size
        scale = float(self._guide_pixel_scale)
        left = int(math.floor(x_position / scale))
        right = int(math.ceil((x_position + tile_size) / scale))
        top = int(math.floor(y_position / scale))
        bottom = int(math.ceil((y_position + tile_size) / scale))
        return left, right, top, bottom

    def _guide_block_bounds(self, tile_x, tile_y):
        """Return guide block pixel bounds for one tile position.

        Args:
            tile_x: tile column index.
            tile_y: tile row index.

        Returns:
            Tuple of left, right, top, and bottom guide pixel indices.
        """
        if self._layout_variation_enabled:
            x_position, y_position = self._warped_guide_origin(tile_x, tile_y)
            return self._guide_block_bounds_at(x_position, y_position)

        left, right = self._guide_x_bounds[tile_x]
        top, bottom = self._guide_y_bounds[tile_y]
        return left, right, top, bottom

    def _guide_block_statistics_at(self, x_position, y_position):
        """Read guide block mean and standard deviation at a canvas position.

        Args:
            x_position: guide sampling origin x in canvas coordinates.
            y_position: guide sampling origin y in canvas coordinates.

        Returns:
            Tuple of mean array and standard deviation array.
        """
        bounds = self._guide_block_bounds_at(x_position, y_position)
        return self._block_statistics_from_bounds(*bounds)

    def _guide_block_statistics(self, tile_x, tile_y):
        """Read guide block mean and standard deviation via integral images.

        Args:
            tile_x: tile column index.
            tile_y: tile row index.

        Returns:
            Tuple of mean array and standard deviation array.
        """
        bounds = self._guide_block_bounds(tile_x, tile_y)
        return self._block_statistics_from_bounds(*bounds)

    def _guide_block_covariance(self, tile_x, tile_y):
        """Read the guide block color covariance for one tile position.

        Args:
            tile_x: tile column index.
            tile_y: tile row index.

        Returns:
            Symmetric three by three covariance array with type float32.
        """
        bounds = self._guide_block_bounds(tile_x, tile_y)
        return self._block_covariance_from_bounds(*bounds)

    def _guide_patch_from_coordinates(self, x_coords, y_coords):
        """Sample and normalize a guide patch from pixel scale one sampling coordinates.

        Args:
            x_coords: guide x sampling coordinates for each patch column.
            y_coords: guide y sampling coordinates for each patch row.

        Returns:
            Flattened normalized patch array.
        """
        guide_width = int(self._guide_width)
        guide_height = int(self._guide_height)
        x_values = numpy.asarray(x_coords, dtype=numpy.float64)
        y_values = numpy.asarray(y_coords, dtype=numpy.float64)
        x_low_raw = numpy.floor(x_values).astype(numpy.int64)
        y_low_raw = numpy.floor(y_values).astype(numpy.int64)
        x_fraction = (x_values - x_low_raw)[None, :, None]
        y_fraction = (y_values - y_low_raw)[:, None, None]

        if self._guide_direct:
            x_low = numpy.clip(x_low_raw, 0, guide_width - 1)
            y_low = numpy.clip(y_low_raw, 0, guide_height - 1)
            x_high = numpy.clip(x_low_raw + 1, 0, guide_width - 1)
            y_high = numpy.clip(y_low_raw + 1, 0, guide_height - 1)
        else:
            x_low = numpy.mod(x_low_raw, guide_width)
            y_low = numpy.mod(y_low_raw, guide_height)
            x_high = numpy.mod(x_low + 1, guide_width)
            y_high = numpy.mod(y_low + 1, guide_height)

        guide = self._guide_array
        patch = (
            guide[numpy.ix_(y_low, x_low)] * (1.0 - y_fraction) * (1.0 - x_fraction)
            + guide[numpy.ix_(y_low, x_high)] * (1.0 - y_fraction) * x_fraction
            + guide[numpy.ix_(y_high, x_low)] * y_fraction * (1.0 - x_fraction)
            + guide[numpy.ix_(y_high, x_high)] * y_fraction * x_fraction
        ).astype(numpy.float32)
        luminance = patch @ _LUMINANCE_WEIGHTS
        luminance_std = max(float(luminance.std()), 1.0)
        normalized = (patch - float(luminance.mean())) / luminance_std
        return normalized.astype(numpy.float32).reshape(-1)

    def _guide_patch_at(self, x_position, y_position):
        """Sample the normalized guide patch at a canvas position at pixel scale one.

        Args:
            x_position: guide sampling origin x in canvas coordinates.
            y_position: guide sampling origin y in canvas coordinates.

        Returns:
            Flattened normalized patch array.
        """
        grid = self._guide_grid
        tile_size = self._tile_size
        scale = float(self._guide_pixel_scale)
        centers = (numpy.arange(grid, dtype=numpy.float32) + 0.5) / float(grid)
        x_coords = (x_position + centers * tile_size) / scale - 0.5
        y_coords = (y_position + centers * tile_size) / scale - 0.5
        return self._guide_patch_from_coordinates(x_coords, y_coords)

    def _guide_patch(self, tile_x, tile_y):
        """Sample the normalized guide patch for one tile position.

        Args:
            tile_x: tile column index.
            tile_y: tile row index.

        Returns:
            Flattened normalized patch array.
        """
        if self._layout_variation_enabled:
            x_position, y_position = self._warped_guide_origin(tile_x, tile_y)
            return self._guide_patch_at(x_position, y_position)

        x_position = float(tile_x * self._step)
        y_position = float(tile_y * self._step)
        return self._guide_patch_at(x_position, y_position)

    def _coarse_context(self, context, axis):
        """Downsample one normalized overlap context strip.

        Args:
            context: normalized overlap strip array.
            axis: zero for the left strip and one for the top strip.

        Returns:
            Flattened coarse descriptor vector.
        """
        _ = axis
        grid = self._seam_grid
        height = int(context.shape[0])
        width = int(context.shape[1])
        coarse = context.reshape(height // grid, grid, width // grid, grid, 3).mean(axis=(1, 3))
        return coarse.reshape(-1)

    def _select_tile(self, tile_x, tile_y, existing):
        """Select and render one tile with its target appearance.

        Args:
            tile_x: tile column index.
            tile_y: tile row index.
            existing: current canvas values in the tile area.

        Returns:
            Tuple of final tile array and selected view index.
        """
        settings = self._settings
        overlap = self._overlap
        tile_size = self._tile_size
        guide_active = self._guide_enabled
        use_guide_appearance = guide_active and self._normalize_fragments

        if guide_active:
            guide_mean, guide_standard = self._guide_block_statistics(tile_x, tile_y)
            guide_patch = self._guide_patch(tile_x, tile_y)
        else:
            guide_mean = self._global_mean
            guide_standard = self._global_std
            guide_patch = None

        if use_guide_appearance:
            target_mean = guide_mean
            target_standard = numpy.maximum(guide_standard, 1.0)
        else:
            target_mean = self._global_mean
            target_standard = self._global_std

        target_covariance = None
        use_covariance_match = use_guide_appearance and bool(settings["appearance"]["covariance_match"])

        if use_covariance_match:
            target_covariance = self._guide_block_covariance(tile_x, tile_y)

        views = self._view_transform.shape[0]
        candidate_count = min(int(settings["candidate_count"]), views)
        candidate_count = max(1, candidate_count)
        shortlist_count = max(1, min(int(settings["shortlist_count"]), candidate_count))
        top_k = max(1, int(settings["top_k"]))
        usage_weight = max(0.0, float(settings["usage_weight"]))
        vein_weight = max(0.0, float(settings["vein_weight"]))
        seam_weight = self._seam_weight
        structure_weight = self._guide_weight if guide_active else 0.0

        candidates = self._random.integers(0, views, size=candidate_count)
        score = numpy.zeros(candidate_count, dtype=numpy.float64)
        has_left = tile_x > 0 and overlap > 0
        has_top = tile_y > 0 and overlap > 0

        if has_left:
            strip = (existing[:, :overlap, :] - target_mean) / target_standard
            context = self._coarse_context(strip, 0)
            descriptor = self._left_descriptor[candidates]
            distances = self._left_norm[candidates] - 2.0 * (descriptor @ context) + float((context * context).sum())
            score += seam_weight * numpy.maximum(distances, 0.0) / float(self._descriptor_left_size)

        if has_top:
            strip = (existing[:overlap, :, :] - target_mean) / target_standard
            context = self._coarse_context(strip, 1)
            descriptor = self._top_descriptor[candidates]
            distances = self._top_norm[candidates] - 2.0 * (descriptor @ context) + float((context * context).sum())
            score += seam_weight * numpy.maximum(distances, 0.0) / float(self._descriptor_top_size)

        if guide_patch is not None:
            descriptor = self._patch_descriptor[candidates]
            distances = (
                self._patch_norm[candidates]
                - 2.0 * (descriptor @ guide_patch)
                + float((guide_patch * guide_patch).sum())
            )
            score += structure_weight * numpy.maximum(distances, 0.0) / float(self._descriptor_patch_size)

        if usage_weight > 0.0:
            score += usage_weight * self._usage[candidates]

        if candidate_count > shortlist_count:
            order = numpy.argpartition(score, shortlist_count - 1)[:shortlist_count]
            shortlist = candidates[order]
        else:
            shortlist = candidates

        shortlist_size = int(shortlist.shape[0])
        short_transforms = self._view_transform[shortlist]
        short_fragments = self._view_fragment[shortlist]
        normalized_views = numpy.empty((shortlist_size, tile_size, tile_size, 3), dtype=numpy.float32)

        for transform_index, (rotation, flip) in enumerate(self._transforms):
            mask = short_transforms == transform_index

            if mask.any():
                normalized_views[mask] = _apply_transform(self._pool[short_fragments[mask]], rotation, flip)

        exact = numpy.zeros(shortlist_size, dtype=numpy.float64)

        if has_left:
            difference = normalized_views[:, :, :overlap, :] * target_standard
            difference += target_mean - existing[:, :overlap, :]
            numpy.square(difference, out=difference)
            errors = difference.mean(axis=(1, 2, 3))
            exact += seam_weight * errors / _GRAY_LEVEL_SQUARED * _SEAM_COST_SCALE

        if has_top:
            difference = normalized_views[:, :overlap, :, :] * target_standard
            difference += target_mean - existing[:overlap, :, :]
            numpy.square(difference, out=difference)
            errors = difference.mean(axis=(1, 2, 3))
            exact += seam_weight * errors / _GRAY_LEVEL_SQUARED * _SEAM_COST_SCALE

        if vein_weight > 0.0 and (has_left or has_top):
            if has_left:
                existing_strip = (existing[:, :overlap, :] - target_mean) / target_standard
                existing_row, existing_column = _luminance_gradients(existing_strip)
                candidate_strip = normalized_views[:, :, :overlap, :]
                row_gradient, column_gradient = _luminance_gradients(candidate_strip)
                row_error = numpy.square(row_gradient - existing_row[None, :, :]).mean(axis=(1, 2))
                column_error = numpy.square(column_gradient - existing_column[None, :, :]).mean(axis=(1, 2))
                exact += vein_weight * _VEIN_COST_SCALE * (row_error + column_error)

            if has_top:
                existing_strip = (existing[:overlap, :, :] - target_mean) / target_standard
                existing_row, existing_column = _luminance_gradients(existing_strip)
                candidate_strip = normalized_views[:, :overlap, :, :]
                row_gradient, column_gradient = _luminance_gradients(candidate_strip)
                row_error = numpy.square(row_gradient - existing_row[None, :, :]).mean(axis=(1, 2))
                column_error = numpy.square(column_gradient - existing_column[None, :, :]).mean(axis=(1, 2))
                exact += vein_weight * _VEIN_COST_SCALE * (row_error + column_error)

        if guide_patch is not None:
            descriptor = self._patch_descriptor[shortlist]
            distances = (
                self._patch_norm[shortlist]
                - 2.0 * (descriptor @ guide_patch)
                + float((guide_patch * guide_patch).sum())
            )
            costs = numpy.maximum(distances, 0.0) / float(self._descriptor_patch_size)
            exact += structure_weight * costs / _STRUCTURE_COST_SCALE

        if usage_weight > 0.0:
            exact += usage_weight * _USAGE_PENALTY_SCALE * self._usage[shortlist]

        sorted_indices = numpy.argsort(exact)

        if top_k > 1 and sorted_indices.size > 1:
            limit = min(top_k, int(sorted_indices.size))

            if self._random.random() < 0.6:
                chosen = int(sorted_indices[0])
            else:
                chosen = int(sorted_indices[int(self._random.integers(1, limit))])
        else:
            chosen = int(sorted_indices[0])

        view_index = int(shortlist[chosen])
        self._usage[view_index] += 1
        chosen_tile = normalized_views[chosen]

        if target_covariance is not None:
            transform = _color_transfer_transform(chosen_tile, target_covariance)
            flattened = chosen_tile.reshape(-1, 3)
            flattened = flattened - flattened.mean(axis=0, keepdims=True)
            rendered = flattened @ transform + target_mean
            tile = numpy.clip(rendered.reshape(chosen_tile.shape), 0.0, 255.0)
        else:
            tile = numpy.clip(chosen_tile * target_standard + target_mean, 0.0, 255.0)

        return tile, view_index

    def _composite_tile(self, buffer, tile_x, tile_y, tile):
        """Blend one selected tile into the row buffer with minimum error cuts.

        Args:
            buffer: row buffer array with shape (tile_size, canvas_width, 3).
            tile_x: tile column index.
            tile_y: tile row index.
            tile: rendered tile array with shape (tile_size, tile_size, 3).
        """
        overlap = self._overlap
        tile_size = self._tile_size
        step = self._step
        x_position = tile_x * step
        region = buffer[:, x_position : x_position + tile_size, :]

        if overlap <= 0 or (tile_x == 0 and tile_y == 0):
            region[:] = tile
            return

        existing = region.copy()
        indices = numpy.arange(tile_size)
        row_indices = indices[:, None]
        column_indices = indices[None, :]
        valid = numpy.zeros((tile_size, tile_size), dtype=bool)
        override = numpy.zeros((tile_size, tile_size), dtype=bool)
        cut_vein_weight = max(0.0, float(self._settings["cut_vein_weight"]))

        if tile_x > 0:
            valid[:, :overlap] = True
            difference = existing[:, :overlap, :] - tile[:, :overlap, :]
            error = (difference * difference).mean(axis=2)

            if cut_vein_weight > 0.0:
                edge_strength = _gradient_magnitude(existing[:, :overlap, :])
                edge_strength = edge_strength + _gradient_magnitude(tile[:, :overlap, :])
                error = error + cut_vein_weight * _CUT_GRADIENT_SCALE * edge_strength

            cut = _vertical_cut(error)
            override |= (column_indices >= cut[:, None]) & (column_indices < overlap)

        if tile_y > 0:
            valid[:overlap, :] = True
            difference = existing[:overlap, :, :] - tile[:overlap, :, :]
            error = (difference * difference).mean(axis=2)

            if cut_vein_weight > 0.0:
                edge_strength = _gradient_magnitude(existing[:overlap, :, :])
                edge_strength = edge_strength + _gradient_magnitude(tile[:overlap, :, :])
                error = error + cut_vein_weight * _CUT_GRADIENT_SCALE * edge_strength

            cut = _vertical_cut(error.T)
            override |= (row_indices >= cut[None, :]) & (row_indices < overlap)

        override |= ~valid
        feather_enabled = bool(self._settings["feather"])
        spline_enabled = bool(self._settings["spline_blend"])

        if feather_enabled and spline_enabled:
            alpha = _smooth_mask(override)
            maximum_radius = max(1, overlap // 2)
            radius = max(1, min(int(self._settings["spline_scale"]), maximum_radius))
            tile_low = _box_blur(tile, radius)
            existing_low = _box_blur(existing, radius)
            tile_high = tile - tile_low
            existing_high = existing - existing_low
            alpha_low = _box_blur(alpha, radius)[:, :, None]
            alpha_high = alpha[:, :, None]
            blended = (
                alpha_low * tile_low
                + (1.0 - alpha_low) * existing_low
                + alpha_high * tile_high
                + (1.0 - alpha_high) * existing_high
            )
            region[:] = blended
        elif feather_enabled:
            alpha = _smooth_mask(override)
            blended = alpha[:, :, None] * tile + (1.0 - alpha[:, :, None]) * existing
            region[:] = blended
        else:
            region[:] = numpy.where(override[:, :, None], tile, existing)

    def prepare(self):
        """Prepare the pool, guide, descriptors, and layout."""
        started = time.time()
        self._prepare_layout()
        self._load_pool()
        self._prepare_appearance()
        self._prepare_guide()
        self._prepare_descriptors()
        self._prepared = True
        self._log(f"Completed quilt preparation in {time.time() - started:.2f} seconds")

    def _sample_guide_comparison_panel(self, width, height, output_width, output_height, crop_x, crop_y, scale):
        """Sample the periodic guide at the comparison resolution aligned with the output crop.

        Args:
            width: comparison panel width in pixels.
            height: comparison panel height in pixels.
            output_width: synthesized output width in pixels.
            output_height: synthesized output height in pixels.
            crop_x: canvas x crop offset of the synthesized output.
            crop_y: canvas y crop offset of the synthesized output.
            scale: integer downscale factor of the comparison panel.

        Returns:
            Guide panel array with shape (height, width, 3) and type uint8.
        """
        guide = self._guide_array
        period_x = int(self._guide_period_x)
        period_y = int(self._guide_period_y)
        _ = output_width, output_height
        guide_scale = float(self._guide_pixel_scale)
        x_coords = (
            float(crop_x) + (numpy.arange(width, dtype=numpy.float64) + 0.5) * float(scale) + 0.5
        ) / guide_scale - 0.5
        x_low_raw = numpy.floor(x_coords).astype(numpy.int64)
        x_fraction = (x_coords - x_low_raw)[None, :, None]

        if self._guide_direct:
            x_low = numpy.clip(x_low_raw, 0, period_x - 1)
            x_high = numpy.clip(x_low_raw + 1, 0, period_x - 1)
        else:
            x_low = numpy.mod(x_low_raw, period_x)
            x_high = numpy.mod(x_low + 1, period_x)

        result = numpy.empty((height, width, 3), dtype=numpy.float32)
        chunk_size = 64

        for row_start in range(0, height, chunk_size):
            row_end = min(height, row_start + chunk_size)
            y_coords = (
                float(crop_y) + (numpy.arange(row_start, row_end, dtype=numpy.float64) + 0.5) * float(scale) + 0.5
            ) / guide_scale - 0.5
            y_low_raw = numpy.floor(y_coords).astype(numpy.int64)
            y_fraction = (y_coords - y_low_raw)[:, None, None]

            if self._guide_direct:
                y_low = numpy.clip(y_low_raw, 0, period_y - 1)
                y_high = numpy.clip(y_low_raw + 1, 0, period_y - 1)
            else:
                y_low = numpy.mod(y_low_raw, period_y)
                y_high = numpy.mod(y_low + 1, period_y)

            patch = (
                guide[numpy.ix_(y_low, x_low)] * (1.0 - y_fraction) * (1.0 - x_fraction)
                + guide[numpy.ix_(y_low, x_high)] * (1.0 - y_fraction) * x_fraction
                + guide[numpy.ix_(y_high, x_low)] * y_fraction * (1.0 - x_fraction)
                + guide[numpy.ix_(y_high, x_high)] * y_fraction * x_fraction
            )
            result[row_start:row_end] = patch

        return numpy.clip(numpy.rint(result), 0, 255).astype(numpy.uint8)

    def _emit_rows(self, writer, preview, comparison, rows, global_start):
        """Emit final canvas rows through the crop window.

        Args:
            writer: streaming Portable Network Graphics writer.
            preview: preview accumulator or None.
            comparison: comparison accumulator or None.
            rows: canvas rows array before the crop.
            global_start: global canvas row index of the first row.
        """
        output_height = self._output_height
        output_width = self._output_width
        crop_y = self._crop_y
        crop_x = self._crop_x
        row_count = int(rows.shape[0])
        global_end = global_start + row_count
        window_start = crop_y
        window_end = crop_y + output_height
        start = max(global_start, window_start)
        end = min(global_end, window_end)

        if end <= start:
            return

        local_start = start - global_start
        local_end = end - global_start
        cropped = rows[local_start:local_end, crop_x : crop_x + output_width, :]
        output_rows = numpy.clip(numpy.rint(cropped), 0, 255).astype(numpy.uint8)
        writer.write_rows(output_rows)

        if preview is not None:
            preview.add_rows(start - window_start, output_rows)

        if comparison is not None:
            comparison.add_rows(start - window_start, output_rows)

    def run(self):
        """Run the quilting assembly and write the output image.

        Raises:
            RuntimeError: if prepare has not been called.
        """
        if not self._prepared:
            raise RuntimeError("QuiltAssembler.prepare must be called before run")

        started = time.time()
        tile_size = self._tile_size
        step = self._step
        canvas_width = self._canvas_width
        canvas_height = self._canvas_height
        output_width = self._output_width
        output_height = self._output_height
        x_count = self._x_count
        y_count = self._y_count
        settings = self._settings

        now = datetime.datetime.now()
        timestamp = (
            f"{now.year:04}{now.month:02}{now.day:02}-{now.hour:02}{now.minute:02}{now.second:02}-{now.microsecond:06}"
        )
        base_name = f"From-{self._fragments_name}-Time-{timestamp}"
        image_name = f"Blended-{base_name}.png"
        image_path = pathlib.Path(str(self._project_path)) / image_name
        preview_name = f"Preview-{base_name}.png"
        preview_path = pathlib.Path(str(self._project_path)) / preview_name
        comparison_name = f"Comparison-{base_name}.png"
        comparison_path = pathlib.Path(str(self._project_path)) / comparison_name
        report_name = f"Quilt-Report-{base_name}.json"
        report_path = pathlib.Path(str(self._project_path)) / report_name

        preview = None

        if bool(settings["save_preview"]):
            preview = _PreviewAccumulator(output_width, output_height, int(settings["preview_max_side"]))

        comparison = None
        save_comparison = bool(settings.get("save_comparison", True))

        if save_comparison and self._guide_enabled:
            comparison_limit = int(settings["comparison_max_side"])
            preview_limit = int(settings["preview_max_side"])
            maximum_output_side = max(int(output_width), int(output_height))
            upper_side = max(preview_limit + 1, (maximum_output_side - 1) // 2)
            comparison_limit = min(comparison_limit, upper_side)
            comparison_limit = max(1, comparison_limit)
            comparison = _PreviewAccumulator(output_width, output_height, comparison_limit)
        elif save_comparison and not self._guide_enabled:
            self._log("Quilt comparison skipped because the guide is disabled")

        buffer = numpy.zeros((tile_size, canvas_width, 3), dtype=numpy.float32)
        layout_lines = []
        record_layout = bool(self._config["save_frag_locations"])
        progress_interval = max(1, y_count // 20)
        total_tiles = x_count * y_count
        done_tiles = 0

        self._log(f"Started quilt assembly:  Tiles: {total_tiles}  Output: {output_width} x {output_height}")

        with png_stream.PngStreamWriter(
            image_path,
            output_width,
            output_height,
            compress_level=int(settings["png_compress_level"]),
        ) as writer:
            for tile_y in range(y_count):
                for tile_x in range(x_count):
                    x_position = tile_x * step
                    existing = buffer[:, x_position : x_position + tile_size, :].copy()
                    tile, view_index = self._select_tile(tile_x, tile_y, existing)

                    if record_layout:
                        location = pathlib.Path(self._frag_locations[int(self._view_fragment[view_index])]).name
                        transform_index = int(self._view_transform[view_index])
                        layout_lines.append(f"{tile_x}\t{tile_y}\t{transform_index}\t{location}\n")

                    self._composite_tile(buffer, tile_x, tile_y, tile)
                    done_tiles += 1

                if tile_y + 1 < y_count:
                    emit_count = step
                else:
                    emit_count = tile_size

                self._emit_rows(writer, preview, comparison, buffer[:emit_count].copy(), tile_y * step)

                if tile_y + 1 < y_count:
                    remaining = tile_size - step
                    buffer[:remaining] = buffer[step:tile_size]
                    buffer[remaining:] = 0.0

                if (tile_y + 1) % progress_interval == 0 or tile_y + 1 == y_count:
                    elapsed = time.time() - started
                    speed = done_tiles / max(elapsed, 1e-6)
                    self._log(
                        f"Quilt row {tile_y + 1} / {y_count}  Tiles {done_tiles} / {total_tiles}"
                        f"  Elapsed: {elapsed:.1f} s  Speed: {speed:.1f} tiles/s"
                    )

        elapsed = time.time() - started
        self._log(f"Saved quilt image at: {image_path}")

        if preview is not None:
            preview_image = _Image.fromarray(preview.get_array(), mode="RGB")
            preview_image.save(preview_path, optimize=True)
            self._log(f"Saved quilt preview at: {preview_path}")

        if comparison is not None:
            generated_panel = comparison.get_array()
            panel_height, panel_width = int(generated_panel.shape[0]), int(generated_panel.shape[1])
            guide_panel = self._sample_guide_comparison_panel(
                panel_width,
                panel_height,
                output_width,
                output_height,
                self._crop_x,
                self._crop_y,
                comparison._scale,
            )
            combined = numpy.concatenate([generated_panel, guide_panel], axis=1)
            comparison_image = _Image.fromarray(combined, mode="RGB")
            comparison_image.save(comparison_path, optimize=True)
            self._log(f"Saved quilt comparison at: {comparison_path}")

        if record_layout:
            layout_path = pathlib.Path(str(self._project_path)) / f"Tile-Layout-{base_name}.txt"
            layout_path.write_text("".join(layout_lines), encoding="utf-8")
            self._log(f"Saved tile layout at: {layout_path}")

        report = {
            "fragments_name": self._fragments_name,
            "fragment_count": len(self._frag_locations),
            "fragment_resolution": int(self._config["frag_resolution"]),
            "tile_size": tile_size,
            "overlap": self._overlap,
            "step": step,
            "tile_grid": {"x": x_count, "y": y_count, "total": total_tiles},
            "canvas_size": {"width": canvas_width, "height": canvas_height},
            "output_size": {"width": output_width, "height": output_height},
            "elapsed_seconds": elapsed,
            "seconds_per_tile": elapsed / max(total_tiles, 1),
            "views": int(self._usage.shape[0]),
            "used_views": int((self._usage > 0).sum()),
            "maximum_view_usage": int(self._usage.max()) if self._usage.size else 0,
            "seed": int(self._seed),
            "settings": self._settings,
            "pool_mean": self._pool_mean.tolist(),
            "pool_standard_deviation": self._pool_std.tolist(),
            "global_mean": self._global_mean.tolist(),
            "global_standard_deviation": self._global_std.tolist(),
            "guide": {
                "enabled": self._guide_enabled,
                "sampling_mode": self._guide_sampling_mode,
                "width": self._guide_original_width,
                "height": self._guide_original_height,
                "pixel_scale": float(self._guide_pixel_scale),
                "periodic_mosaic_width": self._guide_width,
                "periodic_mosaic_height": self._guide_height,
                "padded_width": self._guide_width,
                "padded_height": self._guide_height,
                "layout_variation": {
                    "enabled": self._layout_variation_enabled,
                    "amplitude": float(self._settings["guide"]["layout_variation"]["amplitude"]),
                    "wavelength": float(self._settings["guide"]["layout_variation"]["wavelength"]),
                    "shift_x": float(self._settings["guide"]["layout_variation"]["shift_x"]),
                    "shift_y": float(self._settings["guide"]["layout_variation"]["shift_y"]),
                    "maximum_displacement_x": (
                        float(numpy.abs(self._layout_warp_x).max()) if self._layout_variation_enabled else 0.0
                    ),
                    "maximum_displacement_y": (
                        float(numpy.abs(self._layout_warp_y).max()) if self._layout_variation_enabled else 0.0
                    ),
                },
            },
            "output_image": image_name,
            "preview_image": preview_name if preview is not None else None,
            "comparison_image": comparison_name if comparison is not None else None,
            "comparison_size": (
                {
                    "width": int(comparison.get_array().shape[1]),
                    "height": int(comparison.get_array().shape[0]),
                }
                if comparison is not None
                else None
            ),
        }
        report_path.write_text(json.dumps(report, indent=4), encoding="utf-8")
        self._log(f"Saved quilt report at: {report_path}")
