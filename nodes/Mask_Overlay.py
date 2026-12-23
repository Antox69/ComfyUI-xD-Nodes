import torch
import torch.nn.functional as F

COLORS = {"red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0)}


class Mask_Overlay:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "mask": ("MASK",),
            "color": (list(COLORS),),
            "opacity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("preview",)
    FUNCTION = "run"
    CATEGORY = "xD"

    def run(self, images, mask, color, opacity):
        n, h, w = images.shape[:3]
        mask = mask.to(images.device, images.dtype)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.shape[0] not in (1, n):
            raise ValueError(f"mask has {mask.shape[0]} frames, images has {n}")
        if tuple(mask.shape[1:]) != (h, w):
            mask = F.interpolate(mask.unsqueeze(1), size=(h, w), mode="bilinear").squeeze(1)

        alpha = mask.clamp(0, 1).unsqueeze(-1) * opacity
        tint = images.new_tensor(COLORS[color])
        rgb = images[..., :3]
        return (rgb * (1 - alpha) + tint * alpha,)


NODE_CLASS_MAPPINGS = {"Mask_Overlay": Mask_Overlay}
NODE_DISPLAY_NAME_MAPPINGS = {"Mask_Overlay": "Mask Overlay"}
