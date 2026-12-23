"""Shot Loader: minimal image sequence loader for ComfyUI (exr, jpg, jpeg, png)."""
import os
import re

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  # must be set for EXR support

import cv2
import numpy as np
import torch

EXTENSIONS = ["exr", "jpg", "jpeg", "png"]


def find_frames(shot_path, extension):
    """Map frame number -> file. shot_path is a folder or a name.####.exr pattern."""
    path = os.path.expanduser(shot_path.strip().strip('"'))
    prefix = None
    if not os.path.isdir(path):
        folder, name = os.path.split(path)
        match = re.match(r"^(.*?)(#+|%0?\d*d)\.\w+$", name)
        if not match:
            raise ValueError(f"shot_path is not a folder or #### pattern: {path}")
        path, prefix = folder or ".", match.group(1)
        if not os.path.isdir(path):
            raise ValueError(f"Folder not found: {path}")

    regex = re.compile(rf"^(.*?)(\d+)\.{extension}$", re.IGNORECASE)
    frames = {}
    prefixes = set()
    for name in sorted(os.listdir(path)):
        match = regex.match(name)
        if not match or (prefix is not None and match.group(1) != prefix):
            continue
        prefixes.add(match.group(1))
        number = int(match.group(2))
        if number in frames:
            raise ValueError(
                f"Two files for frame {number}. Use a pattern, e.g. name.####.{extension}")
        frames[number] = os.path.join(path, name)

    if len(prefixes) > 1:
        raise ValueError(
            f"Several sequences in {path}. Use a pattern, e.g. name.####.{extension}")
    if not frames:
        raise ValueError(f"No .{extension} frames found in {path}")
    return frames


def read_image(file, linear_to_srgb):
    # imdecode handles non-ASCII paths on Windows
    image = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read {file}")

    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    elif image.dtype == np.uint16:
        image = image.astype(np.float32) / 65535.0
    else:
        image = np.nan_to_num(image.astype(np.float32))

    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    image = image[..., :3][..., ::-1].copy()  # BGR -> RGB, drop alpha

    if linear_to_srgb and file.lower().endswith(".exr"):
        image = np.clip(image, 0.0, 1.0)
        image = np.where(image <= 0.0031308, image * 12.92,
                         1.055 * np.power(image, 1 / 2.4) - 0.055).astype(np.float32)
    return image


def load_batch(frames, numbers, linear_to_srgb):
    missing = [n for n in numbers if n not in frames]
    if missing:
        raise ValueError(f"Missing frames: {missing[:10]} ({len(missing)} total)")
    images = [read_image(frames[n], linear_to_srgb) for n in numbers]
    if len({i.shape for i in images}) > 1:
        raise ValueError("Frames have different resolutions")
    return torch.from_numpy(np.stack(images))


class ShotLoader:
    @classmethod
    def INPUT_TYPES(cls):
        frame = {"default": 1001, "min": 0, "max": 9999999}
        return {"required": {
            "shot_name": ("STRING", {"default": ""}),
            "shot_path": ("STRING", {"default": ""}),
            "extension": (EXTENSIONS,),
            "start_frame": ("INT", frame),
            "end_frame": ("INT", {**frame, "default": 1100}),
            "reference_frames": ("STRING", {"default": "1001"}),  # e.g. 1001, 1005
            "exr_linear_to_srgb": ("BOOLEAN", {"default": True}),
            "reverse": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE", "IMAGE", "INT", "INT")
    RETURN_NAMES = ("shot_name", "images", "reference_images",
                    "start_frame", "end_frame")
    FUNCTION = "load"
    CATEGORY = "xD"

    def load(self, shot_name, shot_path, extension, start_frame, end_frame,
             reference_frames, exr_linear_to_srgb, reverse=False):
        if end_frame < start_frame:
            raise ValueError("end_frame is lower than start_frame")
        frames = find_frames(shot_path, extension)
        parts = [p.strip() for p in reference_frames.split(",") if p.strip()]
        if not all(p.isdecimal() for p in parts):
            raise ValueError("reference_frames must be numbers, e.g. 1001, 1005")
        if len(parts) > 4:
            raise ValueError("reference_frames allows 4 frames maximum")
        refs = [int(p) for p in parts]
        images = load_batch(frames, range(start_frame, end_frame + 1),
                            exr_linear_to_srgb)
        if reverse:
            images = images.flip(0)  # play end -> start
        # empty box -> use start_frame
        references = load_batch(frames, refs or [start_frame], exr_linear_to_srgb)
        return (shot_name, images, references, start_frame, end_frame)

    @classmethod
    def IS_CHANGED(cls, shot_path, extension, **kwargs):
        # reload when files on disk change
        try:
            frames = find_frames(shot_path, extension)
            return str([(f, os.path.getmtime(f)) for f in frames.values()])
        except (ValueError, OSError):
            return float("nan")


NODE_CLASS_MAPPINGS = {"ShotLoader": ShotLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"ShotLoader": "Shot Loader"}
