"""Hierarchical multi-resolution texture synthesis.

The assembler starts from a small generated guide image.
Each level replaces every coarse block with a higher-resolution fragment quilt whose
guide is the previous level image at an integer guide pixel scale.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import copy
import datetime
import gc
import json
import pathlib
import shutil
import time
import typing

import numpy
from PIL import Image

from aid_post.libs import quilters

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
"""Supported fragment image file extensions."""


def _list_image_files(folder: pathlib.Path) -> list[pathlib.Path]:
    """List image files in a fragment folder in stable name order.

    Args:
        folder (pathlib.Path): Fragment folder path.

    Returns:
        list[pathlib.Path]: Sorted image file paths.
    """
    paths = [
        path
        for path in sorted(folder.iterdir(), key=lambda item: item.name)
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    ]
    return paths


def _resolve_project_path(project_path: pathlib.Path, value: typing.Union[str, pathlib.Path, None]) -> pathlib.Path:
    """Resolve a configured path against the blend project folder.

    Args:
        project_path (pathlib.Path): Blend project folder path.
        value (typing.Union[str, pathlib.Path, None]): Configured path text.

    Returns:
        pathlib.Path: Resolved path.

    Raises:
        ValueError: If the path value is empty.
    """
    text = str(value).strip() if value is not None else ""

    if len(text) == 0:
        raise ValueError("Configured path value cannot be empty")

    path = pathlib.Path(text)

    if not path.is_absolute():
        path = project_path / path

    return path.resolve()


class HierarchicalAssembler:
    """Assemble a multi-resolution texture from generated fragment pools.

    The first level uses a small generated base image as its guide.
    Each following level uses the previous level result as a guide with an
    integer guide pixel scale derived from the fragment resolution and block size.
    Every level uses the guide-aware quilt assembler for structure matching,
    appearance calibration, minimum error cuts, vein continuity, and spline blending.
    """

    def __init__(
        self,
        config: dict,
        project_path: typing.Union[str, pathlib.Path],
        seed: int,
        logln: typing.Callable[..., None],
    ) -> None:
        """Initialize the hierarchical assembler.

        Args:
            config (dict): Verified blenders configuration dictionary.
            project_path (typing.Union[str, pathlib.Path]): Blend project folder path.
            seed (int): Random seed integer.
            logln (typing.Callable[..., None]): Logging function that accepts one line.
        """
        self._config = config
        self._settings = config["hierarchical_assembly"]
        self._quilt_settings = config["quilt_assembly"]
        self._project_path = pathlib.Path(str(project_path)).resolve()
        self._seed = int(seed)
        self._logln = logln
        self._block_size = int(self._settings["block_size"])
        self._base_size = int(self._settings["base_size"])
        self._output_size = int(self._settings["output_size"])
        self._image_count = int(self._settings["image_count"])
        self._levels = list(self._settings["levels"])
        self._tile_size = int(config["frag_resolution"])
        self._work_path = self._project_path / ".hierarchical-work"
        self._prepared = False

    def _log(self, message: str) -> None:
        """Log one progress line.

        Args:
            message (str): Text to log.
        """
        self._logln(str(message), 1)

    def _validate_layout(self) -> tuple[int, int]:
        """Validate the hierarchy geometry and return the level ratio and level count.

        Returns:
            tuple[int, int]: Integer pixel ratio and level count.

        Raises:
            ValueError: If the configured geometry is invalid.
        """
        if len(self._levels) < 1:
            raise ValueError("Hierarchical assembly needs at least one level")

        if self._block_size < 2 or self._tile_size % self._block_size != 0:
            raise ValueError("Fragment resolution must be divisible by the block size")

        ratio = self._tile_size // self._block_size
        expected_size = self._base_size

        for _level in self._levels:
            expected_size *= ratio

        if expected_size != self._output_size:
            raise ValueError(
                f"Hierarchical output size {self._output_size} does not match "
                f"base size {self._base_size} times ratio {ratio} to level count {len(self._levels)}"
            )

        return ratio, len(self._levels)

    def _resolve_base_paths(self) -> list[pathlib.Path]:
        """Resolve the configured base image paths or choose them from the base pool.

        Returns:
            list[pathlib.Path]: Selected base image paths.

        Raises:
            ValueError: If no base image source is configured or found.
        """
        configured_images = list(self._settings.get("base_images") or [])

        if len(configured_images) > 0:
            resolved = [_resolve_project_path(self._project_path, item) for item in configured_images]
            selected = [resolved[index % len(resolved)] for index in range(self._image_count)]
            return selected

        base_pool_value = self._settings.get("base_pool_path")

        if base_pool_value is None or len(str(base_pool_value).strip()) == 0:
            raise ValueError("Hierarchical assembly needs base_images or base_pool_path")

        base_pool_path = _resolve_project_path(self._project_path, base_pool_value)
        candidates = _list_image_files(base_pool_path)

        if len(candidates) < 1:
            raise ValueError(f"No base images were found in: {base_pool_path}")

        random = numpy.random.default_rng((self._seed + 104729) % (2**32))
        replace = self._image_count > len(candidates)
        indices = random.choice(len(candidates), size=self._image_count, replace=replace)
        return [candidates[int(index)] for index in indices]

    def _prepare_base_guide(self, base_path: pathlib.Path, destination: pathlib.Path) -> pathlib.Path:
        """Load one base image and save it at the base guide size.

        Args:
            base_path (pathlib.Path): Selected base image path.
            destination (pathlib.Path): Output guide image path.

        Returns:
            pathlib.Path: Saved guide image path.
        """
        destination.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(str(base_path)) as image:
            converted = image.convert("RGB")

            if converted.size != (self._base_size, self._base_size):
                converted = converted.resize((self._base_size, self._base_size), resample=Image.LANCZOS)

            converted.save(destination)

        return destination

    def _build_level_config(
        self,
        ratio: int,
        level_index: int,
        level_count: int,
        target_size: int,
        guide_path: pathlib.Path,
    ) -> dict:
        """Build the quilt configuration for one hierarchy level.

        Args:
            ratio (int): Integer guide pixel scale from coarse guide to level output.
            level_index (int): Zero-based level index.
            level_count (int): Total level count.
            target_size (int): Level output side length in pixels.
            guide_path (pathlib.Path): Guide image path for this level.

        Returns:
            dict: Quilt assembler configuration for the level.
        """
        level_config = copy.deepcopy(self._config)
        quilt_settings = level_config["quilt_assembly"]
        quilt_settings["enabled"] = True
        quilt_settings["output_width"] = int(target_size)
        quilt_settings["output_height"] = int(target_size)
        final_level = level_index + 1 == level_count
        level_config["save_frag_locations"] = False

        if not final_level:
            quilt_settings["save_preview"] = False
            quilt_settings["save_comparison"] = False

        guide_settings = quilt_settings["guide"]
        guide_settings["enabled"] = True
        guide_settings["image_path"] = str(guide_path)
        guide_settings["pixel_scale"] = int(ratio)
        return level_config

    def prepare(self) -> None:
        """Validate the hierarchy layout and create the work folder."""
        ratio, level_count = self._validate_layout()
        self._work_path.mkdir(parents=True, exist_ok=True)
        self._log(
            f"Hierarchical assembly layout:  Base: {self._base_size}  Output: {self._output_size}\n"
            f"  Ratio: {ratio}  Levels: {level_count}  Images: {self._image_count}\n"
            f"  Fragment resolution: {self._tile_size}  Block size: {self._block_size}"
        )
        self._prepared = True

    def _run_one_level(
        self,
        level: dict,
        level_index: int,
        level_count: int,
        target_size: int,
        guide_path: pathlib.Path,
        fragments_name: str,
        output_path: pathlib.Path,
        level_seed: int,
    ) -> tuple[pathlib.Path, float]:
        """Run one guide-aware quilt level and return its output image path.

        Args:
            level (dict): Verified level configuration dictionary.
            level_index (int): Zero-based level index.
            level_count (int): Total level count.
            target_size (int): Level output side length in pixels.
            guide_path (pathlib.Path): Guide image path for this level.
            fragments_name (str): Output name label for the level.
            output_path (pathlib.Path): Output folder for the level.
            level_seed (int): Random seed for the level.

        Returns:
            tuple[pathlib.Path, float]: Created image path and elapsed seconds.

        Raises:
            FileNotFoundError: If a fragment pool folder or created output image is missing.
        """
        fragments_path = _resolve_project_path(self._project_path, level["fragments_path"])
        fragments = _list_image_files(fragments_path) if fragments_path.is_dir() else []

        if len(fragments) < 1:
            raise FileNotFoundError(f"No fragment images were found for level {level_index + 1}: {fragments_path}")

        output_path.mkdir(parents=True, exist_ok=True)
        level_config = self._build_level_config(
            ratio=self._tile_size // self._block_size,
            level_index=level_index,
            level_count=level_count,
            target_size=target_size,
            guide_path=guide_path,
        )
        started = time.time()

        def level_logln(line: str = "", debug_level: int = 0) -> None:
            """Log one line from the level quilt assembler."""
            _ = debug_level
            self._logln(str(line), 1)

        assembler = quilters.QuiltAssembler(
            level_config,
            [str(path) for path in fragments],
            fragments_name,
            str(output_path),
            level_seed,
            level_logln,
        )
        assembler.prepare()
        before_names = {path.name for path in output_path.glob("Blended-*.png")}
        assembler.run()
        after_paths = sorted(output_path.glob("Blended-*.png"), key=lambda item: item.stat().st_mtime)
        created_paths = [path for path in after_paths if path.name not in before_names]

        if len(created_paths) < 1:
            raise FileNotFoundError(f"Level {level_index + 1} did not write an output image in: {output_path}")

        elapsed = time.time() - started
        del assembler
        gc.collect()
        return created_paths[-1], elapsed

    def _run_one_image(self, image_index: int, base_path: pathlib.Path) -> dict:
        """Run all hierarchy levels for one synthesized image.

        Args:
            image_index (int): Zero-based image index.
            base_path (pathlib.Path): Selected base guide image path.

        Returns:
            dict: Run result record with output path, timings, and level details.
        """
        ratio, level_count = self._validate_layout()
        run_path = self._work_path / f"run-{image_index + 1:02d}"
        run_path.mkdir(parents=True, exist_ok=True)
        base_guide_path = self._prepare_base_guide(base_path, run_path / "level-00-guide.png")
        current_guide_path = base_guide_path
        current_size = self._base_size
        level_records = []
        started = time.time()
        final_output_path = None

        for level_index, level in enumerate(self._levels):
            current_size *= ratio
            level_output_path = run_path / f"level-{level_index + 1:02d}"
            final_level = level_index + 1 == level_count
            fragments_name = (
                f"{self._project_path.name}-{image_index + 1:02d}"
                if final_level
                else f"{self._project_path.name}-{image_index + 1:02d}-level-{level_index + 1:02d}"
            )
            output_path = self._project_path if final_level else level_output_path
            level_seed = (self._seed + image_index * 1009 + level_index * 9176) % (2**32)

            result_path, elapsed = self._run_one_level(
                level=level,
                level_index=level_index,
                level_count=level_count,
                target_size=current_size,
                guide_path=current_guide_path,
                fragments_name=fragments_name,
                output_path=output_path,
                level_seed=level_seed,
            )
            level_record = {
                "level": level_index + 1,
                "downscale": int(level.get("downscale", 0)),
                "output_size": int(current_size),
                "fragments_path": str(_resolve_project_path(self._project_path, level["fragments_path"])),
                "guide_path": str(current_guide_path),
                "output_path": str(result_path),
                "elapsed_seconds": elapsed,
            }
            level_records.append(level_record)
            current_guide_path = result_path

            if final_level:
                final_output_path = result_path

        elapsed_total = time.time() - started

        if not bool(self._settings.get("keep_intermediate", True)):
            shutil.rmtree(run_path, ignore_errors=True)

        return {
            "image_index": image_index + 1,
            "base_image": str(base_path),
            "output_size": {"width": self._output_size, "height": self._output_size},
            "output_path": str(final_output_path) if final_output_path is not None else None,
            "elapsed_seconds": elapsed_total,
            "levels": level_records,
        }

    def run(self) -> dict:
        """Run the complete hierarchical synthesis session.

        Returns:
            dict: Session report dictionary.

        Raises:
            RuntimeError: If prepare has not been called.
        """
        if not self._prepared:
            raise RuntimeError("HierarchicalAssembler.prepare must be called before run")

        started = time.time()
        base_paths = self._resolve_base_paths()
        self._log(f"Hierarchical assembly started:  Images: {self._image_count}  Output: {self._output_size}")
        runs = []

        for image_index, base_path in enumerate(base_paths):
            self._log(f"Hierarchical image {image_index + 1} / {self._image_count}:  Base: {base_path}")
            record = self._run_one_image(image_index, base_path)
            runs.append(record)
            self._log(
                f"Completed hierarchical image {image_index + 1} / {self._image_count}:  "
                f"Output: {record['output_path']}  Elapsed: {record['elapsed_seconds']:.1f} s"
            )

        elapsed = time.time() - started
        now = datetime.datetime.now()
        timestamp = (
            f"{now.year:04}{now.month:02}{now.day:02}-{now.hour:02}{now.minute:02}{now.second:02}-{now.microsecond:06}"
        )
        report_path = self._project_path / f"Hierarchical-Report-Time-{timestamp}.json"
        report = {
            "created_at": now.isoformat(timespec="seconds"),
            "seed": self._seed,
            "output_size": {"width": self._output_size, "height": self._output_size},
            "image_count": self._image_count,
            "elapsed_seconds": elapsed,
            "settings": self._settings,
            "quilt_settings": self._quilt_settings,
            "runs": runs,
        }
        report_path.write_text(json.dumps(report, indent=4) + "\n", encoding="utf-8")
        self._log(f"Saved hierarchical report at: {report_path}")
        return report
