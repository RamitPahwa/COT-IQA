"""GRPO reward for grounded IQA reasoning, graded against a set of distortion objects.

The grader set is the image's known distortions when it has them (synthetic, KADID-style labels) and otherwise the
DistortionQueries prediction for the image (real photos). A sampled chain's cited distortions are parsed from its text:
the rendered "aspect: severity (location); evidence." lines of the curated format, plus "The dominant degradation is X",
plus any taxonomy alias mentioned. A cited location becomes a coarse box from its position words (thirds), or the whole
frame for global wording. Rewards (each in [0, 1]):
  score      exp(-(pred - mos)^2 / (2 sigma^2)), 0 when the answer does not parse
  type       F1 between cited families and grader families (1 when both are empty)
  region     mean best IoU of each cited box against grader boxes of the same family
  severity   share of matched cited objects whose severity is within one rank of the grader's
  coherence  1 - |rank of the worst cited severity (as a 1-5 score) - the stated score| / 4
Total = sum of weights * rewards, gated by format (an unparsable answer gets 0).
"""
from __future__ import annotations
import math, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "reasondata"))
import taxonomy as T  # noqa: E402
from cotiqa.evaluation import parse_output  # noqa: E402

SEV = ["none", "slight", "moderate", "strong", "severe", "extreme"]; SEV_IX = {s: i for i, s in enumerate(SEV)}; SEV_IX["no"] = 0
FAM = [f for f in T.FAMILIES if f != "null"]; FAM_IX = {f: i for i, f in enumerate(FAM)}
LEAF = list(T.LEAF_BY_ID); LEAF_IX = {l: i for i, l in enumerate(LEAF)}
LINE = re.compile(r"([A-Za-z][A-Za-z /_-]{1,40}?):\s*(no|none|slight|moderate|strong|severe|extreme)\s*\(([^)]{0,300})\)", re.I)
DOMINANT = re.compile(r"dominant degradation is ([^.]{2,80})\.", re.I)
VERT = {0: r"\b(top|upper|sky)\b", 1: r"\b(middle|mid|centre|center|central)\b", 2: r"\b(bottom|lower|foreground|ground)\b"}
HORZ = {0: r"\bleft\b", 1: r"\b(centre|center|central|middle)\b", 2: r"\bright\b"}
GLOBAL = re.compile(r"\b(whole|entire|overall|throughout|everywhere|global|all over|full frame|the frame|image)\b", re.I)
_ALIASES = sorted({a.lower() for l in T.LEAVES for a in [l.name, *l.aliases] if len(a) > 3}, key=len, reverse=True)
ALIAS = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ALIASES) + r")\b", re.I)
WEIGHTS = {"score": 1.0, "type": 0.3, "region": 0.2, "severity": 0.1, "coherence": 0.1}
NEGATED = re.compile(r"\b(no|not|without|free (?:of|from)|lack(?:s|ing)? (?:of|any)|absence of|absent|nor|neither|minimal)\b[^.;,]*$", re.I)


def coarse_box(loc: str):
    loc = loc.lower()
    vs = [k for k, p in VERT.items() if re.search(p, loc)]; hs = [k for k, p in HORZ.items() if re.search(p, loc)]
    if not vs and not hs:
        return [0.5, 0.5, 1.0, 1.0] if GLOBAL.search(loc) else None
    y0, y1 = (min(vs) / 3, (max(vs) + 1) / 3) if vs else (0.0, 1.0)
    x0, x1 = (min(hs) / 3, (max(hs) + 1) / 3) if hs else (0.0, 1.0)
    return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def _obj(text, sev, box):
    c = T.canonical(text.strip().replace("_", " "))
    if not c: return None
    kind, key = c
    if kind == "leaf":
        fam = T.family_of(key)
        if fam not in FAM_IX: return None
        return {"family": FAM_IX[fam], "leaf": LEAF_IX[key], "severity": sev, "box": box}
    if key in FAM_IX: return {"family": FAM_IX[key], "leaf": -1, "severity": sev, "box": box}
    return None


def cited_objects(text: str):
    """Distortions a chain cites, one per family (the strongest severity, a box when one is given)."""
    objs = {}
    def add(o):
        if o is None or o["severity"] == 0: return
        prev = objs.get(o["family"])
        if prev is None or (o["severity"] > prev["severity"]) or (prev["box"] is None and o["box"] is not None):
            if prev is not None and o["box"] is None: o["box"] = prev["box"]
            if prev is not None and o["leaf"] < 0: o["leaf"] = prev["leaf"]
            objs[o["family"]] = o
    for aspect, sev, loc in LINE.findall(text):
        add(_obj(aspect, SEV_IX[sev.lower()], coarse_box(loc)))
    for sent in re.split(r"(?<=[.;])\s+", text):  # free-text chains (GR-IQA style): taxonomy aliases, box from the sentence
        for m in ALIAS.finditer(sent):
            if NEGATED.search(sent[max(0, m.start() - 40):m.start()]):  # "free from noise", "no visible blur"
                continue
            name = m.group(1)
            o = _obj(name, -1, coarse_box(sent))
            if o is not None and o["family"] not in objs:
                objs[o["family"]] = o
    for name in DOMINANT.findall(text):
        o = _obj(name, -1, None)
        if o is not None:
            if o["family"] in objs:
                if o["leaf"] >= 0: objs[o["family"]]["leaf"] = o["leaf"]
            else:
                o["severity"] = -1; objs[o["family"]] = o
    return list(objs.values())


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0)); ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih; u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def reward(text: str, mos: float, grader: list, sigma: float = 0.35, weights=None):
    """(total, parts). grader: list of objects {family, leaf, severity (-1 unknown), box or None}."""
    w = weights or WEIGHTS
    pred = parse_output(text, "reasoning")
    if not isinstance(pred, (int, float)):
        return 0.0, {"format": 0.0}
    parts = {"format": 1.0, "score": math.exp(-(float(pred) - mos) ** 2 / (2 * sigma ** 2))}
    cited = cited_objects(text)
    cf, gf = {o["family"] for o in cited}, {o["family"] for o in grader}
    if not cf and not gf: parts["type"] = 1.0
    else:
        tp = len(cf & gf); parts["type"] = 2 * tp / (len(cf) + len(gf)) if (cf or gf) else 1.0
    gby = {}
    for g in grader: gby.setdefault(g["family"], []).append(g)
    ious, sev_ok, n_sev = [], 0, 0
    for o in cited:
        gs = gby.get(o["family"], [])
        if o["box"] is not None and any(g["box"] is not None for g in gs):
            ious.append(max(_iou(o["box"], g["box"]) for g in gs if g["box"] is not None))
        gsev = [g["severity"] for g in gs if g["severity"] >= 0]
        if o["severity"] >= 0 and gsev:
            n_sev += 1; sev_ok += min(abs(o["severity"] - s) for s in gsev) <= 1
    parts["region"] = sum(ious) / len(ious) if ious else 0.0
    parts["severity"] = sev_ok / n_sev if n_sev else 0.0
    worst = max([o["severity"] for o in cited if o["severity"] >= 0], default=0)
    implied = 5.0 - 4.0 * worst / 5.0  # none -> 5, extreme -> 1
    parts["coherence"] = 1.0 - min(abs(implied - float(pred)), 4.0) / 4.0
    total = sum(w[k] * parts[k] for k in w)
    return total, parts
