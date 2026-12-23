import torch


def parse_frames(text):
    """'2-4, 7-9, 12' -> {2, 3, 4, 7, 8, 9, 12}"""
    frames = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        a, b = int(a), int(b or a)
        frames.update(range(min(a, b), max(a, b) + 1))
    return frames


class Custom_Mask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "mask_frames": ("STRING", {"default": "1002-1004, 1007-1009"}),
                "first_frame": ("INT", {"default": 1001, "min": 0, "max": 9999999}),
                "invert": ("BOOLEAN", {"default": False}),
                "reverse": ("BOOLEAN", {"default": False}),
            },
            "optional": {"mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "mask")
    FUNCTION = "run"
    CATEGORY = "xD"

    def run(self, images, mask_frames, first_frame, invert, reverse=False, mask=None):
        n, h, w = images.shape[:3]
        last_frame = first_frame + n - 1

        selected = parse_frames(mask_frames)
        outside = sorted(f for f in selected if not first_frame <= f <= last_frame)
        if outside:
            raise ValueError(f"Frames {outside} are outside {first_frame}-{last_frame}")

        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.shape[0] not in (1, n) or tuple(mask.shape[1:]) != (h, w):
                raise ValueError(f"mask must be {w}x{h} with 1 or {n} frames")

        out = torch.zeros((n, h, w), dtype=torch.float32)
        for i in range(n):
            frame = last_frame - i if reverse else first_frame + i
            if (frame in selected) != invert:
                if mask is None:
                    out[i] = 1.0
                else:
                    out[i] = mask[0 if mask.shape[0] == 1 else i]

        return (images, out)


NODE_CLASS_MAPPINGS = {"Custom_Mask": Custom_Mask}
NODE_DISPLAY_NAME_MAPPINGS = {"Custom_Mask": "Custom Mask"}
