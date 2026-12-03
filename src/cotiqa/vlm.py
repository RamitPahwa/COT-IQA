"""Qwen2.5-VL forward paths for the training arms, plus greedy decoding.

Everything runs one example at a time (batch size 1), so no padding is needed
and every sequence is exactly the prompt, the optional latent or register
positions, and the response. Image features come from the frozen vision tower
and are scattered into the prompt embeddings the same way
Qwen2_5_VLModel.forward does, so the visual tokens and their 3-axis positions
match the standard path.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from PIL import Image

REASONING_PROMPT = ("Assess the visual quality of this image. Inside <think></think>, write three "
                    "sections: 'Image Quality Summary', 'Directions for Improvement' and 'Issues to "
                    "Avoid'. After the closing </think>, give one overall score from 1 to 5 inside "
                    "<answer></answer>, for example <answer>3.5</answer>.")
# Decode-time ablation only: COTIQA_PROMPT_SUFFIX appends domain context (e.g. HDR tone-mapping defects) to the
# reasoning prompt. Unset in every training job, so the trained prompt is unchanged unless a decode config sets it.
REASONING_PROMPT += os.environ.get("COTIQA_PROMPT_SUFFIX", "")
DIRECT_PROMPT = ("Rate the overall visual quality of this image on a scale from 1 (bad) to 5 "
                 "(excellent). Reply with only the number.")
EOS_TOKEN = "<|im_end|>"


MIN_PIXELS, MAX_PIXELS = 3136, 200704  # processor bounds used throughout the project


def parse_scale(spec):
    """A scale is an integer downsampling factor ('2'), a longer-side length in pixels ('L384'), or the full view
    upsampled to at least that many pixels ('U786432'; images already that large are left as they are)."""
    text = str(spec).strip()
    if text[:1].upper() == "L":
        return "longer", int(text[1:])
    if text[:1].upper() == "U":
        return "upto", int(text[1:])
    return "factor", int(text)


def scaled_views(image, scales, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, factor=28):
    """The image at each scale, relative to the size the processor uses for scale 1.

    The processor caps the full image at `max_pixels`, so a factor is applied to that capped
    size; otherwise the 2x view of a large photo comes out at the same resolution as the 1x
    view. A longer-side spec ('L384') resizes so the longer side of the capped view is that many
    pixels, which is how MUSIQ defines its coarse scales. `factor` is the processor's patch size
    times its merge size (28 for Qwen2.5-VL).
    """
    from qwen_vl_utils.vision_process import smart_resize

    height, width = smart_resize(image.height, image.width, factor=factor, min_pixels=min_pixels,
                                 max_pixels=max_pixels)
    views = []
    for spec in scales:
        kind, value = parse_scale(spec)
        if kind == "factor" and value == 1:
            views.append(image)
            continue
        if kind == "upto":
            ratio = min(value, max_pixels) / (image.width * image.height)
            if ratio <= 1:
                views.append(image)
                continue
            ratio = ratio ** 0.5
            views.append(image.resize((round(image.width * ratio), round(image.height * ratio)), Image.BICUBIC))
            continue
        if kind == "factor":
            size = (max(width // value, factor), max(height // value, factor))
        else:
            ratio = value / max(height, width)
            size = (max(round(width * ratio), factor), max(round(height * ratio), factor))
        views.append(image.resize(size, Image.BICUBIC))
    return views


def processor_pixel_bounds(processor):
    """(min_pixels, max_pixels) the processor will apply, so views and teachers can match them."""
    ip = processor.image_processor
    size = getattr(ip, "size", None) or {}
    return (int(getattr(ip, "min_pixels", None) or size.get("shortest_edge", MIN_PIXELS)),
            int(getattr(ip, "max_pixels", None) or size.get("longest_edge", MAX_PIXELS)))


ZOOM_NOTE = ("The last image is an enlarged crop of the region of this image where distortion is most likely "
             "to be visible. ")
ZOOM_NOTE_MANY = ("The last {n} images are enlarged crops of the regions of this image where distortion is most likely "
                  "to be visible. ")


def processor_factor(processor):
    """Side length in pixels of one merged visual token: patch size x spatial merge size."""
    ip = processor.image_processor
    return int(getattr(ip, "patch_size", 14)) * int(getattr(ip, "merge_size", 2))


def zoom_view(image, box, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    """Crop `box` = [x1, y1, x2, y2] (fractions of the image) and enlarge it, keeping its aspect, to the pixel
    count of the processed full view: the single-call version of a zoom-in tool call."""
    from qwen_vl_utils.vision_process import smart_resize

    x1, y1, x2, y2 = box
    left, top = int(round(x1 * image.width)), int(round(y1 * image.height))
    right, bottom = max(int(round(x2 * image.width)), left + 28), max(int(round(y2 * image.height)), top + 28)
    crop = image.crop((left, top, right, bottom))
    height, width = smart_resize(image.height, image.width, factor=28, min_pixels=min_pixels, max_pixels=max_pixels)
    s = ((height * width) / (crop.width * crop.height)) ** 0.5
    return crop.resize((max(round(crop.width * s), 28), max(round(crop.height * s), 28)), Image.LANCZOS)


def detail_box(image, side=512):
    """--zoom-boxes detail: the half-width, half-height window (the size of the sel32_zoom2 crops) with the most
    in-focus fine detail, from the image alone: mean |Laplacian| of the grey image at `side` px on the longer edge,
    windows on a 1/16 x 1/12 grid. Returns [x1, y1, x2, y2] as fractions. Deterministic; numpy and PIL only."""
    import numpy as np

    scale = side / max(image.width, image.height)
    small = image.convert("L").resize((max(8, round(image.width * scale)), max(8, round(image.height * scale))))
    g = np.asarray(small, dtype=np.float32)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    ii = np.pad(lap.cumsum(0).cumsum(1), ((1, 0), (1, 0)))  # integral image
    h, w = g.shape
    wh, ww = h // 2, w // 2
    best, box = -1.0, [0.25, 0.25, 0.75, 0.75]
    for fy in np.arange(0, 0.5 + 1e-6, 1 / 12):
        for fx in np.arange(0, 0.5 + 1e-6, 1 / 16):
            y0, x0 = int(round(fy * h)), int(round(fx * w))
            y1, x1 = min(h, y0 + wh), min(w, x0 + ww)
            total = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
            if total > best:
                best, box = total, [round(float(fx), 4), round(float(fy), 4), round(float(fx) + 0.5, 4), round(float(fy) + 0.5, 4)]
    return box


def detail_boxes(image, k, side=512, max_overlap=0.25):
    """--zoom-crops K: the K detail windows with the most fine detail (detail_box's score and grid), picked greedily,
    each overlapping every earlier pick by at most `max_overlap` of a window's area (relaxed when fewer than k
    windows meet it), so exactly k boxes. The first is detail_box's."""
    import numpy as np

    scale = side / max(image.width, image.height)
    small = image.convert("L").resize((max(8, round(image.width * scale)), max(8, round(image.height * scale))))
    g = np.asarray(small, dtype=np.float32)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    ii = np.pad(lap.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = g.shape
    wh, ww = h // 2, w // 2
    cands = []
    for fy in np.arange(0, 0.5 + 1e-6, 1 / 12):
        for fx in np.arange(0, 0.5 + 1e-6, 1 / 16):
            y0, x0 = int(round(fy * h)), int(round(fx * w))
            y1, x1 = min(h, y0 + wh), min(w, x0 + ww)
            cands.append((float(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]), round(float(fx), 4), round(float(fy), 4)))
    cands.sort(key=lambda c: -c[0])  # stable: ties keep grid order, so the first pick matches detail_box
    picks = []
    for _, fx, fy in cands:
        if all(max(0.0, 0.5 - abs(fx - px)) * max(0.0, 0.5 - abs(fy - py)) <= max_overlap * 0.25 for px, py in picks):
            picks.append((fx, fy))
        if len(picks) == k:
            break
    for _, fx, fy in cands:  # the overlap cap leaves fewer than k (a busy centre): fill with the next-best windows
        if len(picks) == k:
            break
        if (fx, fy) not in picks:
            picks.append((fx, fy))
    return [[fx, fy, round(fx + 0.5, 4), round(fy + 0.5, 4)] for fx, fy in picks]


def atypical_box(image, avoid, side=512, max_overlap=0.25):
    """--zoom-atypical: the half-width, half-height window (detail_box's grid) least like the rest of the image, as a
    contrast to the detail crop `avoid` ([x1, y1, x2, y2]): each window's mean |Laplacian|, luminance and two chroma
    channels (R - G, (R + G) / 2 - B) are z-scored across the windows and the largest norm wins, among windows
    overlapping `avoid` by at most `max_overlap` of a window's area (all windows when none does). Catches flat
    damage the detail measure never picks (colour blocks, local patches, blown or crushed areas)."""
    import numpy as np

    scale = side / max(image.width, image.height)
    small = image.convert("RGB").resize((max(8, round(image.width * scale)), max(8, round(image.height * scale))))
    rgb = np.asarray(small, dtype=np.float32)
    g = rgb.mean(2)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    maps = [lap, g, rgb[..., 0] - rgb[..., 1], (rgb[..., 0] + rgb[..., 1]) / 2 - rgb[..., 2]]
    iis = [np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0))) for m in maps]
    h, w = g.shape
    wh, ww = h // 2, w // 2
    feats, grid = [], []
    for fy in np.arange(0, 0.5 + 1e-6, 1 / 12):
        for fx in np.arange(0, 0.5 + 1e-6, 1 / 16):
            y0, x0 = int(round(fy * h)), int(round(fx * w))
            y1, x1 = min(h, y0 + wh), min(w, x0 + ww)
            n = max(1, (y1 - y0) * (x1 - x0))
            feats.append([(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) / n for ii in iis])
            grid.append((round(float(fx), 4), round(float(fy), 4)))
    f = np.asarray(feats)
    z = np.linalg.norm((f - f.mean(0)) / (f.std(0) + 1e-6), axis=1)
    ax, ay = avoid[0], avoid[1]
    ok = [max(0.0, 0.5 - abs(fx - ax)) * max(0.0, 0.5 - abs(fy - ay)) <= max_overlap * 0.25 for fx, fy in grid]
    order = sorted(range(len(grid)), key=lambda i: -z[i])  # stable: ties keep grid order
    pick = next((i for i in order if ok[i]), order[0])
    fx, fy = grid[pick]
    return [fx, fy, round(fx + 0.5, 4), round(fy + 0.5, 4)]


def crop_list(crop_box):
    """None, one [x1, y1, x2, y2] box, or a list of boxes (--zoom-crops) -> list of boxes."""
    if crop_box is None:
        return []
    return [crop_box] if not isinstance(crop_box[0], (list, tuple)) else list(crop_box)


def build_prompt(processor, image, text: str, scales=(1,), crop_box=None):
    """Return the processed prompt (one image per scale, then the text), ending at the assistant prefix.

    `scales` are integer downsampling factors relative to the processed 1x view (see
    `scaled_views`, using this processor's own pixel bounds). Several scales show the model
    the same picture at several resolutions, each as its own run of visual tokens.
    """
    min_pixels, max_pixels = processor_pixel_bounds(processor)
    images = scaled_views(image, scales, min_pixels, max_pixels, processor_factor(processor))
    crops = crop_list(crop_box)
    if crops:  # --zoom-boxes: the enlarged crop(s) go last, after the scale views
        images += [zoom_view(image, box, min_pixels, max_pixels) for box in crops]
        text = (ZOOM_NOTE if len(crops) == 1 else ZOOM_NOTE_MANY.format(n=len(crops))) + text
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
    message = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], images=images, return_tensors="pt")


def build_text_prompt(processor, text: str):
    """The same chat prompt as build_prompt with no image at all (set 2: Q-Former tokens stand in for the visual tokens)."""
    message = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], return_tensors="pt")


class DeepStack:
    """Qwen3-VL's multi-level visual features of one prompt (the vision tower's second return): the LM adds level i
    to the hidden states at the prompt's image positions after decoder layer i. prefix_state hangs it on the prompt's
    embeds and positions as `.deepstack` (None for Qwen2.5-VL and text-only prompts) and every prefill passes it on in
    the prompt's layout: the prompt comes first, whatever follows it (latents, registers, response) gets no addition.
    """

    __slots__ = ("mask", "embeds")

    def __init__(self, mask, embeds):
        self.mask = mask  # (1, prompt length) bool, True at the image token positions
        self.embeds = embeds  # [(image tokens, D)] per level, in prompt order

    def padded(self, length):
        """The mask over a sequence of `length` tokens that starts with the prompt."""
        return self.mask if self.mask.shape[1] == length else F.pad(self.mask, (0, length - self.mask.shape[1]))


def _split_features(feats):
    """get_image_features -> (per-image features, DeepStack levels or None): Qwen3-VL returns both, Qwen2.5-VL the features."""
    if isinstance(feats, tuple) and len(feats) == 2 and isinstance(feats[1], list):
        return feats[0], feats[1]
    return feats, None


def _attach(embeds, positions, deepstack):
    embeds.deepstack = deepstack
    positions.deepstack = deepstack


def deepstack_of(base, *tensors):
    """The DeepStack a prefix carries (its embeds or positions as prefix_state returned them); None when the model has
    none. A Qwen3-VL prefix that lost it (sliced, cloned, rebuilt) raises, so the omission is never silent."""
    for tensor in tensors:
        if hasattr(tensor, "deepstack"):
            return tensor.deepstack
    if str(getattr(base.config, "model_type", "")).startswith("qwen3_vl"):
        raise RuntimeError("Qwen3-VL prefix without its DeepStack features: pass the tensors prefix_state returned")
    return None


ACTIVE_READER = None  # the installed cotiqa.reader.CrossAttentionReader, if any (set by its install())


def attach_reader(embeds, positions, ctx) -> None:
    """Hang a reader Context on a prompt's tensors (as _attach does with the DeepStack)."""
    embeds.reader_ctx = ctx
    positions.reader_ctx = ctx


def reader_of(*tensors):
    """The reader Context a prefix carries, or None."""
    for tensor in tensors:
        if hasattr(tensor, "reader_ctx"):
            return tensor.reader_ctx
    return None


def _sync_reader(embeds, positions) -> None:
    """Before an LM prefill: a prompt prefix (one prefix_state built, so it carries `.deepstack`) activates its
    reader context, or clears a stale one when it has none; later steps (response tokens, registers) leave the
    active context in place."""
    if ACTIVE_READER is None or not (hasattr(embeds, "deepstack") or hasattr(positions, "deepstack")):
        return
    ctx = reader_of(embeds, positions)
    if ctx is None:
        ACTIVE_READER.clear()
    else:
        ACTIVE_READER.activate([ctx])


def _prefill_kwargs(deepstack, length):
    """Keyword arguments of a language-model prefill over `length` tokens that start with the prompt."""
    if deepstack is None:
        return {}
    return {"visual_pos_masks": deepstack.padded(length), "deepstack_visual_embeds": deepstack.embeds}


def prefix_state_text(base, inputs, device):
    """Embed a text-only prompt: (embeds, positions), 3-axis positions as the standard path gives them for text."""
    inner = base.model
    input_ids = inputs["input_ids"].to(device)
    embeds = inner.get_input_embeddings()(input_ids)
    positions, _ = inner.get_rope_index(input_ids, None, None, attention_mask=inputs["attention_mask"].to(device))
    _attach(embeds, positions, None)
    return embeds, positions


def image_token_ranges(inputs, image_token_id: int):
    """Sequence index range (start, end) of each image's visual tokens, in image order."""
    positions = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0].tolist()
    counts = [int(t * h * w) // 4 for t, h, w in inputs["image_grid_thw"].tolist()]  # 2x2 merge
    ranges, offset = [], 0
    for count in counts:
        ranges.append((positions[offset], positions[offset + count - 1] + 1))
        offset += count
    return ranges


def register_mask(prefix_len: int, image_ranges, n_registers: int, device, n_scoped=None, assign=None, n_views=None, views=None):
    """Boolean SDPA mask (1, 1, K, prefix_len + K) for scale-specific registers.

    Register k sees every prefix token outside the image runs (the prompt), the visual tokens
    of image k, and itself; it never sees the other images or the other registers. Registers with
    index >= n_scoped (default: all scoped) are global: they see every image. `assign`, when given,
    overrides both: the image index of every register, -1 for a global one (several registers per image).
    index >= n_scoped (default: all scoped) are global: they see every image. With `n_views` (the
    scale views; default every image) register k belongs to view k % n_views, and images after the
    scale views (a --zoom-boxes crop) are hidden from the scoped registers. `views` (one view index per
    register, -1 = global) replaces n_scoped and the k % n_views rule when the registers per view differ.
    """
    n_scoped = n_registers if n_scoped is None else n_scoped
    n_views = len(image_ranges) if n_views is None else n_views
    total = prefix_len + n_registers
    allowed = torch.ones(n_registers, total, dtype=torch.bool, device=device)
    allowed[:, prefix_len:] = False
    for k in range(n_registers):
        if assign is not None:
            own = assign[k]
        elif views is not None:
            own = views[k]
        else:
            own = k % n_views if k < n_scoped else -1
        for j, (start, end) in enumerate(image_ranges):
            if own >= 0 and j != own:
                allowed[k, start:end] = False
        allowed[k, prefix_len + k] = True
    return allowed.view(1, 1, n_registers, total)


def prefix_state(base, inputs, device, train_vision=False):
    """Embed the prompt with its image features and return (embeds, positions).

    `train_vision=True` keeps the vision tower in the graph (vision LoRA): its features are not detached.
    """
    inner = base.model
    input_ids = inputs["input_ids"].to(device)
    with torch.set_grad_enabled(bool(train_vision)):
        image_embeds, levels = _split_features(inner.get_image_features(
            inputs["pixel_values"].to(device), inputs["image_grid_thw"].to(device)))
    image_embeds = torch.cat(list(image_embeds), dim=0)
    embeds = inner.get_input_embeddings()(input_ids)
    is_image = input_ids == base.config.image_token_id
    embeds = embeds.masked_scatter(is_image.unsqueeze(-1).expand_as(embeds), image_embeds.to(embeds.dtype))
    positions, _ = inner.get_rope_index(input_ids, inputs["image_grid_thw"].to(device), None,
                                        inputs["attention_mask"].to(device))
    _attach(embeds, positions, None if levels is None else DeepStack(is_image, levels))
    return embeds, positions, image_embeds


def split_views(image_embeds, grid_thw, merge=2, per_unit=1):
    """Per-view visual tokens and merged token grids from the concatenated image features of one prompt.

    Returns ([(N_k, D) tensor of view k, in image order], [(rows, cols) of view k's merged token grid]), the
    layout the LM sees: row-major over rows x cols tokens per view; `per_unit` rows per merged token (4 when
    every patch is kept, --qformer-vision-patches).
    """
    grids = [(int(t) * (int(h) // merge), int(w) // merge) for t, h, w in grid_thw.tolist()]
    counts = [r * c * per_unit for r, c in grids]
    return list(torch.split(image_embeds, counts, dim=0)), grids


class BlockCapture:
    """Intermediate vision-tower features (block `block`'s output; a list of blocks gives their outputs
    concatenated along the channel axis) of the images of the LAST vision forward.

    A forward hook on `base.model.visual.blocks[block]` stores the block output every time the tower runs
    (prefix_state, vision_tokens), so no second vision pass is needed. `tokens(grid_thw)` turns it into one
    token per merged LM visual token: the 4 patches of each 2x2 merge unit are averaged and the tower's window
    permutation is undone, giving row-major tokens per image in image order, exactly aligned with the merged
    tokens `split_views` expects (same recipe as the offline token cache). Width = vision hidden_size
    (1,280 for Qwen2.5-VL-7B, 1,152 for Qwen3-VL-8B), not the merger's out_hidden_size. With `patches=True`
    (--qformer-vision-patches) the 4 patches of every unit are kept instead of averaged, unit-major (unit u's
    patches are rows 4u..4u+3), in the same unit order.
    """

    def __init__(self, base, block, patches=False):
        self.visual = base.model.visual
        self.patches = bool(patches)
        self.blocks = [int(b) for b in (block if isinstance(block, (list, tuple)) else [block])]
        self.block = self.blocks[0]
        self.outs = {}
        self.handles = [self.visual.blocks[b].register_forward_hook(self._hook(b)) for b in self.blocks]

    def _hook(self, b):
        def hook(module, inputs, output):
            self.outs[b] = output[0] if isinstance(output, tuple) else output
        return hook

    @property
    def out(self):  # several blocks: their outputs concatenated along the channel axis, in the order given
        if len(self.outs) < len(self.blocks):
            return None
        return torch.cat([self.outs[b] for b in self.blocks], dim=-1) if len(self.blocks) > 1 else self.outs[self.block]

    @property
    def dim(self):
        return int(self.visual.config.hidden_size) * len(self.blocks)

    @torch.no_grad()
    def tokens(self, grid_thw):
        out = self.out
        if out is None:
            raise RuntimeError("BlockCapture: no vision forward has run yet")
        unit = int(self.visual.spatial_merge_unit)
        units = out.reshape(-1, unit, out.shape[-1])
        if hasattr(self.visual, "get_window_index"):  # Qwen2.5-VL: undo the window permutation (Qwen3-VL has none)
            window_index, _ = self.visual.get_window_index(grid_thw.to(out.device))
            units = units[torch.argsort(window_index)]
        return units.reshape(-1, out.shape[-1]) if self.patches else units.mean(1)


def _per_unit(capture):
    return 4 if capture is not None and getattr(capture, "patches", False) else 1


def view_features(image_embeds, inputs, capture=None):
    """The per-image visual features the vision Q-Former reads: the merged tokens the LM sees, or, with a
    BlockCapture, block-`block` tokens of the same forward at the same positions."""
    feats = capture.tokens(inputs["image_grid_thw"]) if capture is not None else image_embeds
    return split_views(feats, inputs["image_grid_thw"], per_unit=_per_unit(capture))


@torch.no_grad()
def vision_tokens(base, processor, image, scales, device, capture=None, crop_box=None):
    """Frozen vision-tower tokens of every scale view of `image` without a prompt: (views, grids) as split_views.

    The views are the ones build_prompt would show (same pixel bounds and patch factor), so these are the tokens
    the LM would see at the image positions; used for images that get no LM pass (where- and blur-only batches).
    With `capture` (BlockCapture) the block tokens of that forward are returned instead of the merged output.
    """
    min_pixels, max_pixels = processor_pixel_bounds(processor)
    views = scaled_views(image, scales, min_pixels, max_pixels, processor_factor(processor))
    for box in crop_list(crop_box):  # the --zoom-boxes crop(s) as more views, as build_prompt shows them
        views.append(zoom_view(image, box, min_pixels, max_pixels))
    enc = processor.image_processor(images=views, return_tensors="pt")
    feats, _ = _split_features(base.model.get_image_features(enc["pixel_values"].to(device), enc["image_grid_thw"].to(device)))
    merge = int(getattr(processor.image_processor, "merge_size", 2))
    feats = capture.tokens(enc["image_grid_thw"]) if capture is not None else torch.cat(list(feats), dim=0)
    return split_views(feats, enc["image_grid_thw"], merge, per_unit=_per_unit(capture))


def _step(base, embeds, positions, past, use_cache=True, deepstack=None):
    _sync_reader(embeds, positions)
    out = base.model.language_model(inputs_embeds=embeds, position_ids=positions,
                                    past_key_values=past, use_cache=use_cache,
                                    **_prefill_kwargs(deepstack, embeds.shape[1]))
    return out.last_hidden_state, out.past_key_values


def _positions(start: int, length: int, device):
    # Text positions continue from the largest prompt position on all three axes.
    return (start + torch.arange(length, device=device)).view(1, 1, -1).expand(3, 1, -1)


def latent_rollout(base, prefix_embeds, prefix_positions, steps: int):
    """Feed the last hidden state back as the next input for `steps` latent steps.

    Returns (latent_states, last_state, past, next_position). `latent_states` is
    (1, steps, D) and keeps its gradient path to the LoRA weights.
    """
    device = prefix_embeds.device
    hidden, past = _step(base, prefix_embeds, prefix_positions, None,
                         deepstack=deepstack_of(base, prefix_positions, prefix_embeds))
    last = hidden[:, -1:]
    next_position = int(prefix_positions.max()) + 1
    states = []
    for t in range(steps):
        states.append(last)
        hidden, past = _step(base, last, _positions(next_position + t, 1, device), past)
        last = hidden[:, -1:]
    latents = torch.cat(states, dim=1) if states else prefix_embeds[:, :0]
    return latents, last, past, next_position + steps


def _register_step(base, register, past, position: int, dtype, layer=None, mask=None):
    """Feed the register token(s) after the prefix (and any latents) to extend the cache.

    `register` is (K, D). Returns (states (K, D) float, past). The state comes from `layer`
    (index into hidden_states, 0 = embeddings, -1 = post-norm final layer) or the final layer.
    `mask` is an optional boolean (1, 1, K, past_len + K) SDPA mask, True = may attend.
    """
    register = register.view(-1, register.shape[-1])
    count, device = register.shape[0], register.device
    out = base.model.language_model(inputs_embeds=register.to(dtype).unsqueeze(0),
                                    position_ids=_positions(position, count, device),
                                    past_key_values=past, use_cache=True, attention_mask=mask,
                                    output_hidden_states=layer is not None)
    hidden = out.last_hidden_state if layer is None else out.hidden_states[layer]
    return hidden[0].float(), out.past_key_values


def response_loss(base, prefix_embeds, prefix_positions, response_ids, steps: int, register=None,
                  aux_layer=None, reg_mask=None, skip=None):
    """Cross entropy on the response, conditioned on the prompt and any latent steps.

    If `register` (1, D) is given it sits between the prefix and the response in the same
    pass: the response attends to it through the cache, but, as in SPARE, nothing is
    predicted from the register position itself; the first response token is still
    predicted from the last prefix state. Returns (loss, latent_states, register_state,
    response_hidden); register_state is None without a register, and response_hidden
    (1, T, D) holds the last-layer state at every response position for readout losses. Response token indices in
    `skip` are left out of the cross-entropy average (--score-digit-weight scores them on their own).
    """
    device = prefix_embeds.device
    latents, last, past, start = latent_rollout(base, prefix_embeds, prefix_positions, steps)
    reg_state = None
    if register is not None:
        reg_state, past = _register_step(base, register, past, start, prefix_embeds.dtype, aux_layer, reg_mask)
        start += reg_state.shape[0]
    resp_embeds = base.model.get_input_embeddings()(response_ids)
    hidden, _ = _step(base, resp_embeds, _positions(start, response_ids.shape[1], device), past)
    logits = base.lm_head(torch.cat([last, hidden[:, :-1]], dim=1)).float()
    if skip:
        per_token = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), response_ids.reshape(-1), reduction="none")
        keep = torch.ones_like(per_token, dtype=torch.bool)
        keep[list(skip)] = False
        return per_token[keep].mean(), latents, reg_state, hidden
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), response_ids.reshape(-1))
    return loss, latents, reg_state, hidden


def prefix_states(base, inputs_list, device):
    """`prefix_state` for several prompts with one vision-tower call; returns [(embeds, positions)]."""
    inner = base.model
    with torch.no_grad():
        pixels = torch.cat([inputs["pixel_values"] for inputs in inputs_list]).to(device)
        grids = torch.cat([inputs["image_grid_thw"] for inputs in inputs_list]).to(device)
        image_embeds, levels = _split_features(inner.get_image_features(pixels, grids))
        image_embeds = list(image_embeds)
    out, token_offset = [], 0
    for inputs in inputs_list:
        count = inputs["image_grid_thw"].shape[0]
        mine, image_embeds = torch.cat(image_embeds[:count], dim=0), image_embeds[count:]
        input_ids = inputs["input_ids"].to(device)
        embeds = inner.get_input_embeddings()(input_ids)
        is_image = input_ids == base.config.image_token_id
        embeds = embeds.masked_scatter(is_image.unsqueeze(-1).expand_as(embeds), mine.to(embeds.dtype))
        positions, _ = inner.get_rope_index(input_ids, inputs["image_grid_thw"].to(device), None,
                                            inputs["attention_mask"].to(device))
        deepstack = None
        if levels is not None:  # each level covers every prompt's image tokens in order: this prompt's slice
            deepstack = DeepStack(is_image, [level[token_offset:token_offset + mine.shape[0]] for level in levels])
        token_offset += mine.shape[0]
        _attach(embeds, positions, deepstack)
        out.append((embeds, positions))
    return out


def packed_response_loss(base, examples):
    """`response_loss` (no latent steps) for several examples in one packed forward.

    `examples` = [(prefix_embeds (1, L, D), prefix_positions (3, 1, L), response_ids (1, T), register (K, D) or None,
    reg_mask (1, 1, K, L + K) or None)]. Each example is laid out as [prompt | registers | response] with the
    positions `response_loss` gives it, the examples are concatenated, and one forward runs on the packed FA3
    backend (cotiqa.attention.packed): causal within each example, the register rows under their own mask.
    Returns the per-example mean cross entropy, as `response_loss` computes it.
    """
    from cotiqa.attention import packed

    device = examples[0][0].device
    embed = base.model.get_input_embeddings()
    pieces, positions, lengths, registers, predict_rows, targets = [], [], [], [], [], []
    stacks, stack_masks = [], []  # DeepStack of every example (None for Qwen2.5-VL), its mask over the example's rows
    offset = 0
    for prefix_embeds, prefix_positions, response_ids, register, reg_mask in examples:
        length = prefix_embeds.shape[1]
        start = int(prefix_positions.max()) + 1
        stacks.append(deepstack_of(base, prefix_positions, prefix_embeds))
        count = 0 if register is None else register.view(-1, register.shape[-1]).shape[0]
        parts = [prefix_embeds]
        if count:
            parts.append(register.view(count, -1).to(prefix_embeds.dtype).unsqueeze(0))
            registers.append((offset, offset + length, count, reg_mask if reg_mask is not None
                              else torch.ones(1, 1, count, length + count, dtype=torch.bool, device=device)))
        parts.append(embed(response_ids))
        pieces.append(torch.cat(parts, dim=1))
        positions.append(torch.cat([prefix_positions, _positions(start, count + response_ids.shape[1], device)], dim=2))
        total = length + count + response_ids.shape[1]
        # the first response token is predicted from the last prompt state, the rest from the response states
        resp0 = offset + length + count
        predict_rows.append(torch.tensor([offset + length - 1] + list(range(resp0, resp0 + response_ids.shape[1] - 1)),
                                         device=device))
        targets.append(response_ids[0])
        lengths.append(total)
        stack_masks.append(stacks[-1].padded(total) if stacks[-1] is not None
                           else torch.zeros(1, total, dtype=torch.bool, device=device))
        offset += total
    cu = torch.tensor([0] + lengths, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    kwargs = {}
    if any(stack is not None for stack in stacks):  # the packed sequence's image rows, level by level in example order
        present = [stack for stack in stacks if stack is not None]
        kwargs = {"visual_pos_masks": torch.cat(stack_masks, dim=1),
                  "deepstack_visual_embeds": [torch.cat([stack.embeds[i] for stack in present], dim=0)
                                              for i in range(len(present[0].embeds))]}
    with packed(base.model.language_model, cu, max(lengths), registers):
        hidden = base.model.language_model(inputs_embeds=torch.cat(pieces, dim=1), position_ids=torch.cat(positions, dim=2),
                                           use_cache=False, **kwargs).last_hidden_state[0]
    losses = []
    for rows, target in zip(predict_rows, targets):
        logits = base.lm_head(hidden[rows]).float()
        losses.append(F.cross_entropy(logits, target))
    return losses


def register_state(base, prefix_embeds, prefix_positions, register: torch.Tensor, layer=None, mask=None):
    """Forward the prompt plus the register token(s) in one prefix-only pass; returns (K, D) states.

    The response is never part of it. `mask` holds the register rows of the attention pattern,
    (1, 1, K, L + K); the prefix rows stay causal. The state comes from `layer` (index into
    hidden_states) or the post-norm final layer.
    """
    device = prefix_embeds.device
    register = register.view(-1, register.shape[-1])
    count, length = register.shape[0], prefix_embeds.shape[1]
    next_position = int(prefix_positions.max()) + 1
    embeds = torch.cat([prefix_embeds, register.to(prefix_embeds.dtype).unsqueeze(0)], dim=1)
    positions = torch.cat([prefix_positions, _positions(next_position, count, device)], dim=2)
    full_mask = None
    if mask is not None:
        full_mask = torch.tril(torch.ones(length + count, length + count, dtype=torch.bool, device=device))
        full_mask[length:] = mask[0, 0]
        full_mask = full_mask.view(1, 1, length + count, length + count)
    out = base.model.language_model(inputs_embeds=embeds, position_ids=positions, use_cache=False,
                                    attention_mask=full_mask, output_hidden_states=layer is not None,
                                    **_prefill_kwargs(deepstack_of(base, prefix_positions, prefix_embeds), length + count))
    hidden = out.last_hidden_state if layer is None else out.hidden_states[layer]
    return hidden[0, length:].float()


@torch.inference_mode()
def generate_greedy(base, tokenizer, prefix_embeds, prefix_positions, steps: int,
                    max_new_tokens: int, register=None, reg_mask=None):
    """Greedy decoding after the latent steps (and the register(s), when kept at inference).

    Returns (text, token_count, truncated).
    """
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    _, last, past, position = latent_rollout(base, prefix_embeds, prefix_positions, steps)
    if register is not None:
        # The registers only extend the cache; the first token is predicted from the prefix state.
        states, past = _register_step(base, register, past, position, prefix_embeds.dtype, None, reg_mask)
        position += states.shape[0]
    device = prefix_embeds.device
    generated = []
    for _ in range(max_new_tokens):
        token = int(base.lm_head(last)[:, -1].argmax(dim=-1))
        if token == eos_id:
            break
        generated.append(token)
        embeds = base.model.get_input_embeddings()(torch.tensor([[token]], device=device))
        hidden, past = _step(base, embeds, _positions(position, 1, device), past)
        last = hidden[:, -1:]
        position += 1
    text = tokenizer.decode(generated, skip_special_tokens=True)
    return text, len(generated), len(generated) >= max_new_tokens


def _cache_tensors(past):
    """[(keys, values)] per layer of a DynamicCache, each (1, kv_heads, length, dim)."""
    if hasattr(past, "layers"):
        return [(layer.keys, layer.values) for layer in past.layers]
    return list(zip(past.key_cache, past.value_cache))


@torch.inference_mode()
def generate_greedy_batch(base, tokenizer, items, max_new_tokens: int):
    """`generate_greedy` (no latent steps) for several prompts at once; returns [(text, token_count, truncated)].

    `items` = [(prefix_embeds, prefix_positions, register or None, reg_mask or None)]. Each prompt and its
    registers run exactly as in `generate_greedy`, one at a time; their KV caches are then left-padded to a common
    length and the token-by-token loop runs on all of them together, every example at its own positions, the pad
    slots masked out. The first token is predicted from the last prompt state, as in `generate_greedy`.
    """
    outputs = decode_batch(base, tokenizer, items, max_new_tokens)
    return [(text, count, truncated) for text, count, truncated, _ in outputs]


@torch.inference_mode()
def decode_batch(base, tokenizer, items, max_new_tokens: int, repeat: int = 1, temperature: float = 0.0, generator=None):
    """The batched decoding loop of `generate_greedy_batch`, optionally sampling `repeat` continuations per prompt.

    temperature 0 is greedy (argmax); temperature > 0 samples from softmax(logits / temperature) with no top-p, so
    the log-probabilities a trainer computes at the same temperature are those of the sampling distribution.
    Returns [(text, token_count, truncated, token_ids)], `repeat` consecutive entries per prompt.
    """
    from transformers import DynamicCache

    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    device = items[0][0].device
    lasts, caches, starts = [], [], []
    for prefix_embeds, prefix_positions, register, reg_mask in items:
        _, last, past, position = latent_rollout(base, prefix_embeds, prefix_positions, 0)
        if register is not None:
            states, past = _register_step(base, register, past, position, prefix_embeds.dtype, None, reg_mask)
            position += states.shape[0]
        layers = _cache_tensors(past)
        for _ in range(repeat):
            lasts.append(last)
            caches.append(layers)
            starts.append(position)
    count = len(caches)
    lengths = [layers[0][0].shape[2] for layers in caches]
    longest = max(lengths)
    cache = DynamicCache()
    for layer in range(len(caches[0])):
        keys = torch.cat([F.pad(c[layer][0], (0, 0, longest - n, 0)) for c, n in zip(caches, lengths)])
        values = torch.cat([F.pad(c[layer][1], (0, 0, longest - n, 0)) for c, n in zip(caches, lengths)])
        cache.update(keys, values, layer)
    del caches
    padded = len(set(lengths)) > 1
    valid = torch.zeros(count, longest, dtype=torch.bool, device=device)
    for i, n in enumerate(lengths):
        valid[i, longest - n:] = True
    last = torch.cat(lasts)
    positions = torch.tensor(starts, device=device)
    generated = [[] for _ in range(count)]
    finished = [False] * count
    for step in range(max_new_tokens):
        logits = base.lm_head(last)[:, -1].float()
        if temperature > 0:
            tokens = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=generator)[:, 0]
        else:
            tokens = logits.argmax(dim=-1)
        for i, token in enumerate(tokens.tolist()):
            if finished[i]:
                continue
            if token == eos_id:
                finished[i] = True
            else:
                generated[i].append(token)
        if all(finished) or step == max_new_tokens - 1:
            break
        valid = torch.cat([valid, torch.ones(count, 1, dtype=torch.bool, device=device)], dim=1)
        embeds = base.model.get_input_embeddings()(tokens[:, None])
        step_positions = (positions + step).view(1, count, 1).expand(3, count, 1)
        # Equal-length caches need no mask, so the step runs on the model's own backend (FA3 under
        # flash_attention_3, as generate_greedy does); otherwise a 4-D mask hides the pad slots (SDPA).
        mask = None if padded is False else valid[:, None, None, :]
        out = base.model.language_model(inputs_embeds=embeds, position_ids=step_positions, past_key_values=cache,
                                        use_cache=True, attention_mask=mask)
        last = out.last_hidden_state[:, -1:]
    return [(tokenizer.decode(g, skip_special_tokens=True), len(g), len(g) >= max_new_tokens) for g in generated]


@torch.inference_mode()
def decode_batch(base, tokenizer, items, max_new_tokens: int, repeat: int = 1, temperature: float = 0.0, generator=None):
    """The batched decoding loop of `generate_greedy_batch`, optionally sampling `repeat` continuations per prompt.

    temperature 0 is greedy (argmax); temperature > 0 samples from softmax(logits / temperature) with no top-p, so
    the log-probabilities a trainer computes at the same temperature are those of the sampling distribution.
    Returns [(text, token_count, truncated, token_ids)], `repeat` consecutive entries per prompt.
    """
    from transformers import DynamicCache

    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    device = items[0][0].device
    lasts, caches, starts = [], [], []
    for prefix_embeds, prefix_positions, register, reg_mask in items:
        _, last, past, position = latent_rollout(base, prefix_embeds, prefix_positions, 0)
        if register is not None:
            states, past = _register_step(base, register, past, position, prefix_embeds.dtype, None, reg_mask)
            position += states.shape[0]
        layers = _cache_tensors(past)
        for _ in range(repeat):
            lasts.append(last)
            caches.append(layers)
            starts.append(position)
    count = len(caches)
    if ACTIVE_READER is not None:  # one reader context per prompt, repeated like the caches; none -> no reading
        ctxs = [reader_of(prefix_embeds, prefix_positions) for prefix_embeds, prefix_positions, *_ in items]
        if all(c is not None for c in ctxs):
            ACTIVE_READER.activate(ctxs, repeat)
        else:
            ACTIVE_READER.clear()
    lengths = [layers[0][0].shape[2] for layers in caches]
    longest = max(lengths)
    cache = DynamicCache()
    for layer in range(len(caches[0])):
        keys = torch.cat([F.pad(c[layer][0], (0, 0, longest - n, 0)) for c, n in zip(caches, lengths)])
        values = torch.cat([F.pad(c[layer][1], (0, 0, longest - n, 0)) for c, n in zip(caches, lengths)])
        cache.update(keys, values, layer)
    del caches
    padded = len(set(lengths)) > 1
    valid = torch.zeros(count, longest, dtype=torch.bool, device=device)
    for i, n in enumerate(lengths):
        valid[i, longest - n:] = True
    last = torch.cat(lasts)
    positions = torch.tensor(starts, device=device)
    generated = [[] for _ in range(count)]
    finished = [False] * count
    for step in range(max_new_tokens):
        logits = base.lm_head(last)[:, -1].float()
        if temperature > 0:
            tokens = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=generator)[:, 0]
        else:
            tokens = logits.argmax(dim=-1)
        for i, token in enumerate(tokens.tolist()):
            if finished[i]:
                continue
            if token == eos_id:
                finished[i] = True
            else:
                generated[i].append(token)
        if all(finished) or step == max_new_tokens - 1:
            break
        valid = torch.cat([valid, torch.ones(count, 1, dtype=torch.bool, device=device)], dim=1)
        embeds = base.model.get_input_embeddings()(tokens[:, None])
        step_positions = (positions + step).view(1, count, 1).expand(3, count, 1)
        # Equal-length caches need no mask, so the step runs on the model's own backend (FA3 under
        # flash_attention_3, as generate_greedy does); otherwise a 4-D mask hides the pad slots (SDPA).
        mask = None if padded is False else valid[:, None, None, :]
        out = base.model.language_model(inputs_embeds=embeds, position_ids=step_positions, past_key_values=cache,
                                        use_cache=True, attention_mask=mask)
        last = out.last_hidden_state[:, -1:]
    if ACTIVE_READER is not None:
        ACTIVE_READER.clear()
    return [(tokenizer.decode(g, skip_special_tokens=True), len(g), len(g) >= max_new_tokens, g) for g in generated]
