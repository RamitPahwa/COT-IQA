"""MUSIQ block-L tokens computed inside the training step, so MUSIQ can be fine-tuned (train_arm.py --musiq-train).

The tokens are the ones cache_musiq_tokens.py stores: pyiqa's multiscale patches of the image scaled to [-1, 1],
MUSIQ's ResNet stem, embedding, hash-spatial and scale embeddings and CLS, then the first `layer` transformer blocks;
the output of block `layer` without CLS. Blocks after `layer`, the final norm and the head are dropped, so they cost
nothing and get no gradient.

pyiqa's package __init__ files import its whole model zoo (transformers >= 5, which the training environment does not
have); only the MUSIQ module and the patch utility are needed, so the packages are stubbed and those modules imported
directly. Install pyiqa without its dependencies (`uv pip install --no-deps pyiqa==0.1.16`).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

import numpy as np
import torch
from torch import nn


def import_musiq():
    """(pyiqa.archs.musiq_arch, get_multiscale_patches) without running any pyiqa __init__."""
    if "pyiqa" in sys.modules:  # stubbed (or imported) before
        root = list(sys.modules["pyiqa"].__path__)[0]
    else:
        spec = importlib.util.find_spec("pyiqa")
        if spec is None:
            raise ImportError("pyiqa is not installed (uv pip install --no-deps pyiqa==0.1.16)")
        root = spec.submodule_search_locations[0]
    for name, sub in (("pyiqa", ""), ("pyiqa.archs", "archs"), ("pyiqa.data", "data"), ("pyiqa.utils", "utils"),
                      ("pyiqa.matlab_utils", "matlab_utils")):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            stub.__path__ = [os.path.join(root, sub) if sub else root]
            sys.modules[name] = stub
    from pyiqa.matlab_utils import padding  # musiq_arch imports these two names from the package itself

    sys.modules["pyiqa.matlab_utils"].ExactPadding2d = padding.ExactPadding2d
    sys.modules["pyiqa.matlab_utils"].exact_padding_2d = padding.exact_padding_2d
    from pyiqa.archs import musiq_arch
    from pyiqa.data.multiscale_trans_util import get_multiscale_patches

    return musiq_arch, get_multiscale_patches


class MusiqTokens(nn.Module):
    """image (PIL) -> (T, 384) block-`layer` tokens, differentiable in MUSIQ's weights."""

    def __init__(self, weights: str = "imagenet_pretrain", layer: int = 7, state_path: str | None = None):
        super().__init__()
        arch, self._patches = import_musiq()
        net = arch.MUSIQ(pretrained=False, num_class=10 if weights == "ava" else 1)
        if state_path:  # a fine-tuned trunk saved by train_arm --musiq-train
            state = torch.load(state_path, map_location="cpu", weights_only=True)
        else:
            state = torch.hub.load_state_dict_from_url(arch.default_model_urls[weights], map_location="cpu")
            state = state.get("params", state)
        keep = list(net.transformer_encoder.transformer.keys())[:layer]
        net.transformer_encoder.transformer = nn.ModuleDict({k: net.transformer_encoder.transformer[k] for k in keep})
        del net.head
        own = net.state_dict()
        loaded = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        missing = sorted(set(own) - set(loaded))
        if missing:
            raise RuntimeError(f"MUSIQ weights miss {len(missing)} trunk tensors, e.g. {missing[:3]}")
        net.load_state_dict(loaded)
        self.net, self.layer = net, layer
        self.opts = dict(net.data_preprocess_opts)

    def patches(self, image):
        """pyiqa's multiscale patches (1, T, 3*P*P + 3): pixels, then hse, scale id and mask in the last three columns."""
        x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        x = x.to(next(self.parameters()).device)
        with torch.no_grad():
            return self._patches((x - 0.5) * 2, **self.opts)

    def forward(self, image):
        net = self.net
        x = self.patches(image)
        b, seq_len, _ = x.shape
        spatial, scale, mask = x[:, :, -3], x[:, :, -2], x[:, :, -1].bool()
        x = x[:, :, :-3].reshape(-1, 3, net.patch_size, net.patch_size)
        x = net.block1(net.root_pool(net.gn_root(net.conv_root(x))))
        x = net.embedding(x.permute(0, 2, 3, 1).reshape(b, seq_len, -1))
        enc = net.transformer_encoder
        x = enc.posembed_input(x, spatial)
        if enc.use_scale_emb:
            x = enc.scaleembed_input(x, scale)
        x = torch.cat([enc.cls.repeat(b, 1, 1), x], dim=1)
        mask = torch.cat([torch.ones((b, 1)).to(mask), mask], dim=1)
        x = enc.dropout(x)
        for block in enc.transformer.values():
            x = block(x, mask)
        return x[0, 1:]


def image_tokens(musiq: MusiqTokens, image, box=None, max_pixels: int = 1003520):
    """Block-L tokens of `image`; with a zoom box, followed by the native-scale tokens of its enlarged crop.

    The two layouts of the token caches: cache_musiq_tokens.py without a box, cache_musiq_zoom.py with one (the crop
    made by cotiqa.vlm.zoom_view at `max_pixels`, the policy's processor bound).
    """
    tokens = musiq(image)
    if box is None:
        return tokens
    from cotiqa.vlm import zoom_view

    crop = zoom_view(image, box, 3136, max_pixels)
    patches = musiq.patches(crop)[0]
    native = (patches[:, -2] == patches[:, -2].max()) & patches[:, -1].bool()
    return torch.cat([tokens, musiq(crop)[native]])
