"""Ground-truth distortion tables for the synthetic IQA sets, parsed from file names, tied to the unified taxonomy.

KADID-10k: I<ref>_<type 01-25>_<level 1-5>.png. TID2013: i<ref>_<type 01-24>_<level 1-5>.bmp. CSIQ: <ref>.<CODE>.<level>.png.
LIVE release 2: folder per type (graded, no level). PIPAL (validation release): A<ref>_10_<code>.bmp, 40 codes whose order
against the journal's sub-type table is unverified, so PIPAL carries score-only ground truth. Synthesized sets
(scripts/reasondata/synth) carry their distortion dict in the manifest row itself.

Every ground-truth dict carries the legacy (type_name, category) pair the v1/v2 records were verified with, plus the
taxonomy `leaf`, `leaf_name` and `family` (scripts/reasondata/taxonomy.py). match_distortion() uses the taxonomy aliases
when a leaf is present and falls back to the legacy synonym tables otherwise, so old records verify as before.

Severity words: scale "v2" (records up to 2026-10-25) = slight / moderate / moderate / strong / severe for levels 1-5;
scale "v3" = slight / moderate / strong / severe / extreme (one word per level, rank == level). SEVERITY_RANK covers both.
"""
from __future__ import annotations
import re

try:
    from taxonomy import KADID_TO_LEAF, TID2013_TO_LEAF, CSIQ_TO_LEAF, LIVE_TO_LEAF, LEAF_BY_ID, FAMILY_ALIASES, _norm  # noqa: F401
except Exception:  # pragma: no cover - taxonomy module missing: legacy behaviour only
    KADID_TO_LEAF = TID2013_TO_LEAF = CSIQ_TO_LEAF = LIVE_TO_LEAF = {}; LEAF_BY_ID = {}; FAMILY_ALIASES = {}
    def _norm(s):  # type: ignore
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace("-", " ").replace("_", " "))).strip()

KADID = {
    1: ("gaussian blur", "blur"), 2: ("lens blur", "blur"), 3: ("motion blur", "blur"),
    4: ("color diffusion", "color"), 5: ("color shift", "color"), 6: ("color quantization", "color"),
    7: ("color saturation decrease", "color"), 8: ("color saturation increase", "color"),
    9: ("JPEG 2000 compression", "compression"), 10: ("JPEG compression", "compression"),
    11: ("white noise", "noise"), 12: ("white noise in color components", "noise"), 13: ("impulse noise", "noise"),
    14: ("multiplicative noise", "noise"), 15: ("denoising artifacts", "noise"),
    16: ("brightening", "exposure"), 17: ("darkening", "exposure"), 18: ("mean shift", "exposure"),
    19: ("jitter", "geometry"), 20: ("non-eccentricity patch", "geometry"), 21: ("pixelation", "geometry"),
    22: ("quantization", "contrast"), 23: ("color blocks", "geometry"), 24: ("over-sharpening", "sharpness"),
    25: ("contrast change", "contrast"),
}
KADID_DIRECTION = {7: "decrease", 8: "increase", 16: "increase", 17: "decrease"}
TID2013 = {
    1: ("additive Gaussian noise", "noise"), 2: ("additive noise in color components", "noise"), 3: ("spatially correlated noise", "noise"),
    4: ("masked noise", "noise"), 5: ("high-frequency noise", "noise"), 6: ("impulse noise", "noise"), 7: ("quantization noise", "contrast"),
    8: ("gaussian blur", "blur"), 9: ("image denoising", "noise"), 10: ("JPEG compression", "compression"), 11: ("JPEG 2000 compression", "compression"),
    12: ("JPEG transmission errors", "compression"), 13: ("JPEG 2000 transmission errors", "compression"), 14: ("non-eccentricity pattern noise", "geometry"),
    15: ("local block-wise distortions", "geometry"), 16: ("mean shift", "exposure"), 17: ("contrast change", "contrast"),
    18: ("change of color saturation", "color"), 19: ("multiplicative Gaussian noise", "noise"), 20: ("comfort noise", "noise"),
    21: ("lossy compression of noisy images", "compression"), 22: ("color quantization with dither", "color"), 23: ("chromatic aberrations", "color"),
    24: ("sparse sampling and reconstruction", "blur"),
}
CSIQ = {"AWGN": ("white noise", "noise"), "BLUR": ("gaussian blur", "blur"), "contrast": ("contrast change", "contrast"),
        "fnoise": ("pink noise", "noise"), "JPEG": ("JPEG compression", "compression"), "jpeg2000": ("JPEG 2000 compression", "compression")}
LIVE = {"fastfading": ("fast-fading channel errors", "compression"), "gblur": ("gaussian blur", "blur"),
        "jp2k": ("JPEG 2000 compression", "compression"), "jpeg": ("JPEG compression", "compression"), "wn": ("white noise", "noise")}
PIPAL_NOTE = "PIPAL validation file names carry one of 40 codes (00-74) whose order against the journal sub-type table is unverified; score-only ground truth."

# words a rationale may use for each legacy ground-truth type (lower-case substrings); kept for v1/v2 records
SYNONYMS = {
    "gaussian blur": ["blur", "soft", "out of focus", "defocus", "unsharp"], "lens blur": ["blur", "defocus", "out of focus", "soft"],
    "motion blur": ["motion blur", "smear", "streak", "camera shake", "blur"],
    "color diffusion": ["color bleed", "colour bleed", "diffus", "smeared color", "color halo"], "color shift": ["color cast", "colour cast", "tint", "shifted color", "color shift"],
    "color quantization": ["banding", "posteriz", "quantiz", "flat color", "color steps"],
    "color saturation decrease": ["desaturat", "washed out", "muted", "dull color", "greyish", "grayish", "low saturation"],
    "color saturation increase": ["oversaturat", "over-saturat", "too saturated", "garish", "vivid to excess", "high saturation"],
    "JPEG 2000 compression": ["ringing", "blur", "wavelet", "compression", "smear", "jpeg 2000", "jpeg2000"],
    "JPEG compression": ["block", "jpeg", "compression", "mosquito", "ringing", "8x8"],
    "white noise": ["noise", "grain", "speckle", "static"], "white noise in color components": ["color noise", "chroma noise", "colored noise", "noise", "speckle"],
    "impulse noise": ["salt", "pepper", "impulse", "specks", "dots", "noise"], "multiplicative noise": ["noise", "grain", "speckle"],
    "denoising artifacts": ["over-smooth", "oversmooth", "waxy", "plastic", "smeared texture", "denois", "loss of texture", "painterly"],
    "pink noise": ["noise", "grain", "mottl"],
    "brightening": ["too bright", "overexpos", "washed out", "bright", "lifted shadows", "blown"], "darkening": ["too dark", "underexpos", "dim", "dark", "crushed"],
    "mean shift": ["bright", "dark", "offset", "exposure", "shifted"], "jitter": ["jitter", "misalign", "shifted lines", "wobble", "displaced", "jagged"],
    "non-eccentricity patch": ["patch", "displaced", "misplaced block", "copied region", "duplicated", "inconsisten"],
    "pixelation": ["pixelat", "blocky", "low resolution", "mosaic", "upscal"], "quantization": ["banding", "posteriz", "quantiz", "steps", "flat"],
    "color blocks": ["block", "patch", "colored square", "rectangle", "artifact"], "over-sharpening": ["oversharpen", "over-sharpen", "halo", "crunchy", "sharpening artifact", "edge halo"],
    "contrast change": ["contrast", "flat", "washed out", "harsh", "crushed"], "fast-fading channel errors": ["block", "corrupt", "transmission", "artifact", "glitch", "smear"],
}
CATEGORY_WORDS = {"blur": ["blur", "soft", "focus", "sharp"], "color": ["color", "colour", "saturat", "tint", "cast", "hue"],
                  "compression": ["compress", "block", "ringing", "jpeg", "artifact"], "noise": ["noise", "grain", "speckle"],
                  "exposure": ["expos", "bright", "dark", "light"], "geometry": ["pixel", "jitter", "misalign", "block", "patch"],
                  "contrast": ["contrast", "flat", "banding", "posteriz"], "sharpness": ["sharp", "halo", "crisp"]}
DIRECTION_WORDS = {
    "decrease": ["desaturat", "washed out", "muted", "dull", "greyish", "grayish", "low saturation", "undersaturat", "faded", "too dark", "underexpos", "darken", "dim"],
    "increase": ["oversaturat", "over-saturat", "too saturated", "garish", "overly vivid", "high saturation", "excessively vivid", "too bright", "overexpos", "brighten", "blown"],
}
LEVEL_SEVERITY_V2 = {1: "slight", 2: "moderate", 3: "moderate", 4: "strong", 5: "severe"}
LEVEL_SEVERITY_V3 = {1: "slight", 2: "moderate", 3: "strong", 4: "severe", 5: "extreme"}
LEVEL_SEVERITY = LEVEL_SEVERITY_V3           # default for new tasks (scale "v3")
SEVERITY_RANK = {"none": 0, "slight": 1, "moderate": 2, "strong": 3, "severe": 4, "extreme": 5}
SEVERITY_WORDS = ["none", "slight", "moderate", "strong", "severe", "extreme"]


def level_severity(level: int | None, scale: str = "v3"):
    if level is None: return None
    tab = LEVEL_SEVERITY_V2 if scale == "v2" else LEVEL_SEVERITY_V3
    return tab[max(1, min(5, int(level)))]


def _with_leaf(d: dict, leaf_id: str | None, direction: str | None = None):
    if leaf_id and leaf_id in LEAF_BY_ID:
        lf = LEAF_BY_ID[leaf_id]; d["leaf"] = leaf_id; d["leaf_name"] = lf.name; d["family"] = lf.family
    if direction: d["direction"] = direction
    return d


def distortion_from_id(dataset: str, image_id: str, scale: str = "v3"):
    """Ground-truth distortion dict (schema: ground_truth.distortion) or None for authentic / unlabelled sets."""
    name = image_id.rsplit("/", 1)[-1]
    if dataset.startswith("kadid"):
        m = re.match(r"I\d+_(\d+)_(\d+)\.png$", name)
        if not m: return None
        t, lvl = int(m.group(1)), int(m.group(2)); tn, cat = KADID[t]
        d = {"type_id": t, "type_name": tn, "category": cat, "level": lvl, "level_scale": [1, 5], "severity": level_severity(lvl, scale), "source": "filename"}
        return _with_leaf(d, KADID_TO_LEAF.get(t), KADID_DIRECTION.get(t))
    if dataset.startswith("tid2013"):
        m = re.match(r"i(\d+)_(\d+)_(\d)\.bmp$", name, re.I)
        if not m: return None
        t, lvl = int(m.group(2)), int(m.group(3))
        if t not in TID2013: return None
        tn, cat = TID2013[t]
        d = {"type_id": t, "type_name": tn, "category": cat, "level": lvl, "level_scale": [1, 5], "severity": level_severity(lvl, scale), "source": "filename"}
        return _with_leaf(d, TID2013_TO_LEAF.get(t))
    if dataset.startswith("csiq"):
        m = re.match(r"[^.]+\.([A-Za-z0-9]+)\.(\d)(\.png)?$", name)   # manifest ids omit the extension, file names carry it
        if not m or m.group(1) not in CSIQ: return None
        tn, cat = CSIQ[m.group(1)]; lvl = int(m.group(2))
        d = {"type_id": m.group(1), "type_name": tn, "category": cat, "level": lvl, "level_scale": [1, 5], "severity": level_severity(min(lvl, 5), scale), "source": "filename"}
        return _with_leaf(d, CSIQ_TO_LEAF.get(m.group(1)), "decrease" if m.group(1) == "contrast" else None)
    if dataset.startswith("live"):
        folder = image_id.split("/")[-2] if "/" in image_id else None
        if folder in LIVE:
            tn, cat = LIVE[folder]
            d = {"type_id": folder, "type_name": tn, "category": cat, "level": None, "level_scale": None, "severity": None, "source": "filename"}
            return _with_leaf(d, LIVE_TO_LEAF.get(folder))
        return None
    if dataset.startswith("pipal"):
        m = re.match(r"A\d+_(\d+)_(\d+)", name)
        if not m: return None
        return {"type_id": f"{m.group(1)}_{m.group(2)}", "type_name": None, "category": None, "level": None, "level_scale": None, "severity": None, "source": "filename"}
    return None


def synth_distortion(row: dict, scale: str = "v3"):
    """Ground-truth dict for a row of a synthesized-set manifest (scripts/reasondata/synth/make_set.py)."""
    leaf = row.get("leaf"); lvl = row.get("level")
    if row.get("kind") == "mixture" and row.get("chain"):
        parts = [c["leaf"] for c in row["chain"]]
        d = {"type_id": "+".join(parts), "type_name": " then ".join(LEAF_BY_ID[p].name if p in LEAF_BY_ID else p for p in parts), "category": "mixture",
             "level": None, "level_scale": None, "severity": row.get("severity"), "source": "manifest", "chain": row["chain"], "kind": "mixture"}
        return _with_leaf(d, parts[0]) | {"leaves": parts}
    if leaf == "none":
        return {"type_id": "none", "type_name": "none", "category": "none", "level": 0, "level_scale": [0, 5], "severity": "none", "source": "manifest", "leaf": "none", "family": "null", "kind": "pristine"}
    lf = LEAF_BY_ID.get(leaf)
    d = {"type_id": leaf, "type_name": lf.name if lf else leaf, "category": lf.family if lf else None, "level": lvl, "level_scale": [1, 5],
         "severity": level_severity(lvl, scale) if lvl else row.get("severity"), "source": "manifest", "kind": row.get("kind", "single"),
         "region": row.get("region"), "params": row.get("params")}
    return _with_leaf(d, leaf, (row.get("params") or {}).get("direction"))


# ----------------------------------------------------------------------------------------------------- matching

def _aliases(leaf_id: str):
    lf = LEAF_BY_ID.get(leaf_id)
    return [_norm(a) for a in ([lf.name] + list(lf.aliases))] if lf else []


def _mentions(text_norm: str, aliases) -> bool:
    return any(a and f" {a} " in text_norm for a in aliases)


def mentions_leaf(leaf_id: str, text: str) -> bool:
    return _mentions(f" {_norm(text)} ", _aliases(leaf_id))


def mentions_family(family: str, text: str) -> bool:
    t = f" {_norm(text)} "
    if _mentions(t, [_norm(a) for a in FAMILY_ALIASES.get(family, [])]): return True
    return any(_mentions(t, _aliases(l.id)) for l in LEAF_BY_ID.values() if l.family == family)


def _direction_ok(expected: dict, text: str) -> bool:
    want = {"up": "increase", "increase": "increase", "strengthen": "increase", "over": "increase",
            "down": "decrease", "decrease": "decrease", "weaken": "decrease", "under": "decrease"}.get(str(expected.get("direction") or "").lower())
    if not want: return True
    other = "increase" if want == "decrease" else "decrease"
    t = text.lower()
    has_want = any(w in t for w in DIRECTION_WORDS[want]); has_other = any(w in t for w in DIRECTION_WORDS[other])
    return has_want or not has_other


def match_distortion(expected: dict | None, found: dict | None, free_text: str = ""):
    """How well a rationale's identified distortion agrees with ground truth: 'type', 'category', 'none' or None (no truth).

    With a taxonomy leaf on the ground truth: 'type' when the identified type name or the rationale text names the leaf
    (any alias) with a compatible direction; 'category' when they name the family (or another leaf of it) or the
    identified category equals the family; 'none' otherwise. Mixtures count 'type' when every component leaf is named,
    'category' when at least one is. Without a leaf: the legacy synonym tables."""
    if not expected or not expected.get("type_name"): return None
    found = found or {}
    tn = found.get("type_name") or ""; cat = found.get("category") or ""
    text = " ".join([free_text or "", tn, cat])
    if expected.get("leaf") == "none":
        return "type" if (mentions_leaf("none", tn) or cat == "none" or not tn or tn.lower() == "none") else "none"
    if expected.get("leaves"):  # mixture
        named = [l for l in expected["leaves"] if mentions_leaf(l, text)]
        if len(named) == len(expected["leaves"]): return "type"
        if named or any(mentions_family(LEAF_BY_ID[l].family, text) for l in expected["leaves"] if l in LEAF_BY_ID): return "category"
        return "none"
    if expected.get("leaf") and expected["leaf"] in LEAF_BY_ID:
        fam = LEAF_BY_ID[expected["leaf"]].family
        if (mentions_leaf(expected["leaf"], tn) or mentions_leaf(expected["leaf"], text)) and _direction_ok(expected, text): return "type"
        if cat.lower() == fam or mentions_family(fam, text) or mentions_leaf(expected["leaf"], text): return "category"
        # legacy words still count as a category hit (e.g. 'exposure' for tone leaves)
        if expected.get("category") and any(w in text.lower() for w in CATEGORY_WORDS.get(expected["category"], [])): return "category"
        return "none"
    low = text.lower()
    if any(w in low for w in SYNONYMS.get(expected["type_name"], [])): return "type"
    if expected.get("category") and any(w in low for w in CATEGORY_WORDS.get(expected["category"], [])): return "category"
    return "none"
