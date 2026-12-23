# ComfyUI-xD-Nodes

Custom nodes for image sequence work in ComfyUI. All appear under the **xD** category.

| Node | What it does |
|---|---|
| Shot Loader | Loads an EXR, JPG or PNG sequence, plus up to 4 reference frames |
| Custom Mask | Masks chosen frames, e.g. `1002-1004, 1007` |
| Mask Overlay | Previews a mask as a red, green or blue tint |

## Install

Run inside `ComfyUI/custom_nodes`, using ComfyUI's Python, then restart ComfyUI:

    git clone https://github.com/YOUR-USERNAME/ComfyUI-xD-Nodes
    pip install -r ComfyUI-xD-Nodes/requirements.txt

## Notes

- `exr_linear_to_srgb` is on by default and clips values above 1.0. Turn it off to keep HDR values.
- If Shot Loader's `reverse` is on, turn on `reverse` in Custom Mask too.
- If a folder holds several sequences, give a pattern such as `name.####.exr`.
- All frames load into RAM at once, so long 4K shots can run out of memory.
