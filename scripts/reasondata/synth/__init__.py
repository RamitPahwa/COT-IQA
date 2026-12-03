"""Synthetic, graded, labelled image distortions for the COT-IQA reasoning dataset.

    from synth.distort import OPERATORS, apply_regional, apply_chain
    img, params = OPERATORS["gaussian_blur"].apply(pil_image, level=3, rng=np.random.default_rng(0))

`distort.py` holds the operators (one per taxonomy leaf that can be synthesised), `make_set.py` the CLI that builds a
set from the KADIS-700k pristine images, `preview.py` the contact sheets and the monotonicity check.
"""
from .distort import OPERATORS, LEVELS, SKIPPED, Operator, apply_chain, apply_regional, describe, severity_word  # noqa: F401
