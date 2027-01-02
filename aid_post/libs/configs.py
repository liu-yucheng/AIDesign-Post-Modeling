"""Configurations."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from os import path as ospath

from aid_post.libs import defaults, utils

_join = ospath.join
_load_json = utils.load_json
_save_json = utils.save_json


class Config:
    """Config base class."""

    default_loc = None
    """Default location."""
    default_name = None
    """Default name."""

    @classmethod
    def load(cls, from_file):
        """Loads the config from a file to a dict.

        Args:
            from_file: a file location

        Returns:
            to_dict: the loaded dict
        """
        from_file = str(from_file)
        to_dict = _load_json(from_file)
        to_dict = dict(to_dict)
        return to_dict

    @classmethod
    def load_default(cls):
        """Loads the default config.

        Returns:
            result: the result
        """
        result = cls.load(cls.default_loc)
        return result

    @classmethod
    def load_from_path(cls, path):
        """Loads the config named cls.default_name from a path.

        Args:
            path: a path

        Returns:
            result: the result
        """
        path = str(path)
        loc = _join(path, cls.default_name)
        result = cls.load(loc)
        return result

    @classmethod
    def save(cls, from_dict, to_file):
        """Saves a config from a dict to a file.

        Args:
            from_dict: a status dict to save
            to_file: a file location
        """
        from_dict = dict(from_dict)
        to_file = str(to_file)
        _save_json(from_dict, to_file)

    @classmethod
    def save_to_path(cls, from_dict, path):
        """Saves the config from a dict to a file named cls.default_name in a path.

        Args:
            from_dict: a dict to save
            path: a path
        """
        from_dict: dict = from_dict
        path = str(path)
        loc = _join(path, cls.default_name)
        cls.save(from_dict, loc)

    @classmethod
    def verify(cls, from_dict):
        """Verifies a config from a dict.

        Args:
            from_dict: a status dictionary to verify

        Returns:
            result: the verified dict"""
        from_dict: dict = from_dict
        result = from_dict
        return result


class BlendersConfig(Config):
    """Blenders config."""

    default_loc = _join(defaults.default_blend_project_path, defaults.blenders_config_name)
    default_name = defaults.blenders_config_name

    @classmethod
    def _verify_int_nonable(cls, from_dict, key):
        """Verify the integer nonable."""
        val = from_dict[key]

        if val is not None:
            val = int(val)

        from_dict[key] = val

    @classmethod
    def _verify_bool(cls, from_dict, key):
        """Verify the bool."""
        val = from_dict[key]
        val = bool(val)
        from_dict[key] = val

    @classmethod
    def _verify_int_ge_2_even(cls, from_dict, key):
        """Verify the integer greater than or equal to 2 even."""
        val = from_dict[key]
        val = int(val)

        if val < 0:
            val *= -1

        if val < 2:
            val = 2

        if not val % 2 == 0:
            val += 1

        from_dict[key] = val

    @classmethod
    def _verify_int_ge_2(cls, from_dict, key):
        """Verify the integer greater than or equal to 2."""
        val = from_dict[key]
        val = int(val)

        if val < 0:
            val *= -1

        if val < 2:
            val = 2

        from_dict[key] = val

    @classmethod
    def _verify_int_ge_0(cls, from_dict, key):
        """Verify the integer greater than or equal to 0."""
        val = from_dict[key]
        val = int(val)

        if val < 0:
            val *= -1

        from_dict[key] = val

    @classmethod
    def _verify_int_ge_0_le_255(cls, from_dict, key):
        """Verify the integer greater than or equal to 0 less than or equal to 255."""
        val = from_dict[key]
        val = int(val)

        if val < 0:
            val *= -1

        if val > 255:
            val = 255

        from_dict[key] = val

    @classmethod
    def _verify_float_list(cls, from_dict, key):
        """Verify the float list."""
        val = from_dict[key]
        val = [float(elem) for elem in val]
        from_dict[key] = val

    @classmethod
    def _verify_bool_with_default(cls, from_dict, key, default):
        """Verify one boolean value and insert the default when missing."""
        if key in from_dict:
            cls._verify_bool(from_dict, key)
        else:
            from_dict[key] = bool(default)

    @classmethod
    def _verify_int_with_default(cls, from_dict, key, default, minimum, maximum=None, multiple=None):
        """Verify one integer value with bounds and insert the default when missing."""
        if key in from_dict:
            val = int(from_dict[key])
        else:
            val = int(default)

        if val < minimum:
            val = int(minimum)

        if maximum is not None and val > maximum:
            val = int(maximum)

        if multiple is not None and multiple > 1:
            val = int(round(val / float(multiple))) * int(multiple)

            if val < minimum:
                val = int(minimum)

            if maximum is not None and val > maximum:
                val = int(maximum)

            if val % int(multiple) != 0:
                val = max(int(minimum), val - val % int(multiple))

        from_dict[key] = val

    @classmethod
    def _verify_float_with_default(cls, from_dict, key, default, minimum, maximum=None):
        """Verify one float value with bounds and insert the default when missing."""
        if key in from_dict:
            val = float(from_dict[key])
        else:
            val = float(default)

        if val < minimum:
            val = float(minimum)

        if maximum is not None and val > maximum:
            val = float(maximum)

        from_dict[key] = val

    @classmethod
    def _verify_optional_color(cls, from_dict, key):
        """Verify one optional three channel color list."""
        if key not in from_dict or from_dict[key] is None:
            from_dict[key] = None
            return

        val = [float(elem) for elem in from_dict[key]]

        if len(val) != 3:
            from_dict[key] = None
        else:
            from_dict[key] = val

    @classmethod
    def _verify_optional_string(cls, from_dict, key):
        """Verify one optional string value."""
        if key not in from_dict or from_dict[key] is None:
            from_dict[key] = None
        else:
            from_dict[key] = str(from_dict[key])

    @classmethod
    def verify(cls, from_dict):
        """Verify the operation."""
        from_dict: dict = from_dict
        from_dict = super().verify(from_dict)

        cls._verify_int_nonable(from_dict, "manual_seed")
        cls._verify_bool(from_dict, "random_frags")
        avoid_rand_dups_key = "avoid_random_duplicates"

        if avoid_rand_dups_key in from_dict:
            cls._verify_bool(from_dict, avoid_rand_dups_key)
        else:
            from_dict[avoid_rand_dups_key] = False
        # end if

        cls._verify_bool(from_dict, "random_flipping")
        rand_rot_key = "random_rotating"

        if rand_rot_key in from_dict:
            cls._verify_bool(from_dict, rand_rot_key)
        else:
            from_dict[rand_rot_key] = False
        # end if

        cls._verify_int_ge_2_even(from_dict, "frag_resolution")
        cls._verify_int_ge_2(from_dict, "x_frag_count")
        cls._verify_int_ge_2(from_dict, "y_frag_count")
        save_frag_locs_key = "save_frag_locations"

        if save_frag_locs_key in from_dict:
            cls._verify_bool(from_dict, "save_frag_locations")
        else:
            from_dict[save_frag_locs_key] = False
        # end if

        frag_res_overrides_key = "frag_resolution_overrides"
        apply_key = "apply"
        x_res_key = "x_resolution"
        y_res_key = "y_resolution"

        if frag_res_overrides_key in from_dict:
            subdict = from_dict[frag_res_overrides_key]
            cls._verify_bool(subdict, apply_key)
            cls._verify_int_ge_2_even(subdict, x_res_key)
            cls._verify_int_ge_2_even(subdict, y_res_key)
        else:
            from_dict[frag_res_overrides_key] = {}
            subdict = from_dict[frag_res_overrides_key]
            subdict[apply_key] = False
            subdict[x_res_key] = 64
            subdict[y_res_key] = 64
        # end if

        frags_grid_key = "frags_grid"
        save_key = "save"
        pad_key = "padding"
        pad_bright_key = "padding_brightness"

        if frags_grid_key in from_dict:
            subdict = from_dict[frags_grid_key]
            cls._verify_bool(subdict, save_key)
            cls._verify_int_ge_0(subdict, pad_key)
            cls._verify_int_ge_0_le_255(subdict, pad_bright_key)
        else:
            from_dict[frags_grid_key] = {}
            subdict = from_dict[frags_grid_key]
            subdict[save_key] = False
            subdict[pad_key] = 2
            subdict[pad_bright_key] = 16
        # end if

        subdict = from_dict[frags_grid_key]
        pad_color_key = "padding_color_overrides"
        apply_key = "apply"
        red_key = "red"
        green_key = "green"
        blue_key = "blue"

        if pad_color_key in subdict:
            subdict2 = subdict[pad_color_key]
            cls._verify_bool(subdict2, apply_key)
            cls._verify_int_ge_0_le_255(subdict2, red_key)
            cls._verify_int_ge_0_le_255(subdict2, green_key)
            cls._verify_int_ge_0_le_255(subdict2, blue_key)
        else:
            subdict[pad_color_key] = {}
            subdict2 = subdict[pad_color_key]
            subdict2[apply_key] = False
            subdict2[red_key] = 255
            subdict2[green_key] = 255
            subdict2[blue_key] = 255
        # end if

        cust_grad_key = "custom_gradient"
        enabled_key = "enabled"
        coefs_key = "coefficients"
        exps_key = "exponents"

        if cust_grad_key in from_dict:
            subdict = from_dict[cust_grad_key]
            cls._verify_bool(subdict, enabled_key)
            cls._verify_float_list(subdict, coefs_key)
            cls._verify_float_list(subdict, exps_key)
        else:
            from_dict[cust_grad_key] = {}
            subdict = from_dict[cust_grad_key]
            subdict[enabled_key] = False
            subdict[coefs_key] = [float(1)]
            subdict[exps_key] = [float(1)]
        # end if

        quilt_key = "quilt_assembly"

        if quilt_key in from_dict:
            subdict = from_dict[quilt_key]
        else:
            from_dict[quilt_key] = {}
            subdict = from_dict[quilt_key]
        # end if

        cls._verify_bool_with_default(subdict, "enabled", False)
        minimum_tile = int(from_dict["frag_resolution"])
        cls._verify_int_with_default(subdict, "output_width", 15360, 0)
        cls._verify_int_with_default(subdict, "output_height", 15360, 0)
        maximum_overlap = max(0, minimum_tile // 2)
        cls._verify_int_with_default(subdict, "overlap", min(24, maximum_overlap), 0, maximum_overlap, multiple=4)
        cls._verify_int_with_default(subdict, "candidate_count", 512, 32, None)
        cls._verify_int_with_default(subdict, "shortlist_count", 16, 4, None)
        cls._verify_int_with_default(subdict, "top_k", 3, 1, 8)
        cls._verify_float_with_default(subdict, "usage_weight", 0.02, 0.0)
        cls._verify_bool_with_default(subdict, "allow_flipping", True)
        cls._verify_bool_with_default(subdict, "allow_rotating", True)
        cls._verify_bool_with_default(subdict, "feather", True)
        cls._verify_float_with_default(subdict, "vein_weight", 0.5, 0.0)
        cls._verify_float_with_default(subdict, "cut_vein_weight", 0.5, 0.0)
        cls._verify_bool_with_default(subdict, "spline_blend", True)
        cls._verify_int_with_default(subdict, "spline_scale", 4, 1, 64)
        cls._verify_int_with_default(subdict, "png_compress_level", 6, 0, 9)
        cls._verify_bool_with_default(subdict, "save_preview", True)
        cls._verify_int_with_default(subdict, "preview_max_side", 1600, 64, None)
        cls._verify_bool_with_default(subdict, "save_comparison", True)
        cls._verify_int_with_default(subdict, "comparison_max_side", 4096, 64, None)

        guide_key = "guide"

        if guide_key in subdict:
            guide = subdict[guide_key]
        else:
            subdict[guide_key] = {}
            guide = subdict[guide_key]
        # end if

        cls._verify_bool_with_default(guide, "enabled", False)
        cls._verify_optional_string(guide, "image_path")
        cls._verify_float_with_default(guide, "structure_weight", 1.0, 0.0)
        cls._verify_float_with_default(guide, "seam_weight", 1.0, 0.0)
        cls._verify_int_with_default(guide, "patch_grid", 16, 4, 32, multiple=4)
        cls._verify_int_with_default(guide, "pixel_scale", 1, 1, 64)
        cls._verify_int_with_default(guide, "max_guide_side", 2048, 256, None)

        variation_key = "layout_variation"

        if variation_key in guide:
            variation = guide[variation_key]
        else:
            guide[variation_key] = {}
            variation = guide[variation_key]
        # end if

        cls._verify_bool_with_default(variation, "enabled", True)
        cls._verify_float_with_default(variation, "amplitude", 0.05, 0.0, 0.30)
        cls._verify_float_with_default(variation, "wavelength", 0.60, 0.15, 2.0)
        cls._verify_float_with_default(variation, "shift_x", 0.0, -0.25, 0.25)
        cls._verify_float_with_default(variation, "shift_y", 0.0, -0.25, 0.25)
        cls._verify_int_with_default(variation, "mode_count", 4, 1, 8)
        cls._verify_int_with_default(variation, "seed_offset", 7919, 0, None)

        appearance_key = "appearance"

        if appearance_key in subdict:
            appearance = subdict[appearance_key]
        else:
            subdict[appearance_key] = {}
            appearance = subdict[appearance_key]
        # end if

        cls._verify_bool_with_default(appearance, "normalize_fragments", True)
        cls._verify_bool_with_default(appearance, "covariance_match", True)
        cls._verify_optional_color(appearance, "target_mean")
        cls._verify_optional_color(appearance, "target_std")
        cls._verify_optional_string(appearance, "reference_image")

        hierarchy_key = "hierarchical_assembly"

        if hierarchy_key in from_dict:
            hierarchy = from_dict[hierarchy_key]
        else:
            from_dict[hierarchy_key] = {}
            hierarchy = from_dict[hierarchy_key]

        cls._verify_bool_with_default(hierarchy, "enabled", False)
        cls._verify_int_with_default(hierarchy, "output_size", 16384, 64, None, multiple=4)
        cls._verify_int_with_default(hierarchy, "image_count", 1, 1, None)
        cls._verify_int_with_default(hierarchy, "block_size", 16, 2, None)
        cls._verify_int_with_default(hierarchy, "base_size", minimum_tile, 2, None)
        cls._verify_optional_string(hierarchy, "base_pool_path")
        cls._verify_optional_string(hierarchy, "external_guide_path")
        cls._verify_float_with_default(hierarchy, "external_guide_weight", 1.0, 0.0, 1.0)
        cls._verify_optional_string(hierarchy, "appearance_guide_path")
        cls._verify_float_with_default(hierarchy, "appearance_guide_strength", 1.0, 0.0, 1.0)
        cls._verify_int_with_default(hierarchy, "appearance_guide_low_resolution", 1024, 64, 4096)
        cls._verify_float_with_default(hierarchy, "appearance_guide_detail_gain", 1.0, 0.0, 4.0)
        cls._verify_bool_with_default(hierarchy, "keep_intermediate", True)

        if "base_images" not in hierarchy or hierarchy["base_images"] is None:
            hierarchy["base_images"] = []
        else:
            hierarchy["base_images"] = [str(item) for item in hierarchy["base_images"]]

        if "levels" not in hierarchy or hierarchy["levels"] is None:
            hierarchy["levels"] = []
        else:
            normalized_levels = []

            for level in hierarchy["levels"]:
                if not isinstance(level, dict):
                    raise ValueError("hierarchical_assembly.levels items must be dictionaries")

                fragments_path = level.get("fragments_path")

                if fragments_path is None or len(str(fragments_path).strip()) == 0:
                    raise ValueError("hierarchical_assembly.levels items need a fragments_path value")

                downscale_value = level.get("downscale", 0)
                normalized_levels.append(
                    {
                        "downscale": int(downscale_value) if downscale_value is not None else 0,
                        "fragments_path": str(fragments_path),
                    }
                )

            hierarchy["levels"] = normalized_levels

        result: dict = from_dict
        return result
