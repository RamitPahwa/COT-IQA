"""Unified distortion taxonomy for the COT-IQA reasoning dataset.

Built 2026-10-25 from three literature inventories (dataset/taxonomy/survey_*.md): the LIVE / Bovik lineage
2003-2026, the non-LIVE synthetic benchmarks (TID, CSIQ, KADID/KADIS, PIPAL, BAPPS, PieAPP, ImageNet-C, DQ-495K ...),
and the authentic / reasoning-era vocabularies (KonIQ++, SPAQ, SEAGULL, ViDA-UGC, Q-Bench, DepictQA, Q-Insight ...).

Design: a closed, hierarchical vocabulary. Every leaf carries the verbatim names other datasets use for it (aliases),
where exact ground truth exists for it (truth), which authentic sets carry soft or attribute labels for it (soft),
and whether we can synthesize it ourselves (synth). `canonical()` maps free text to a leaf or a family, which is what
the verifier needs; `coverage()` / `to_markdown()` produce the tables in the construction-notes doc.

This module does not change `distortions.py` or the verifier; it is the reference vocabulary the next version of
both will be wired to once the user has signed off on it.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

FAMILIES: dict[str, str] = {
    "noise": "random or patterned pixel-level fluctuation added to the signal",
    "blur": "loss of fine detail from optics, motion, filtering or resampling",
    "compression": "codec artefacts: blocking, ringing, smearing, banding, palette reduction",
    "transmission": "channel errors and misplaced or corrupted blocks and patches",
    "color": "saturation, cast, fringing, chroma smearing",
    "tone": "exposure, brightness, contrast, sharpening, tone mapping, uneven illumination",
    "spatial": "pixelation, aliasing, geometric warps",
    "environment": "scene-side degradation: haze, fog, rain, snow",
    "processing": "artefacts left by enhancement, restoration or retouching algorithms",
    "generative": "artefacts of learned generators: implausible structure, hallucinated texture",
    "null": "no distortion, or an intentional effect that resembles one",
}

# Datasets referred to in `truth` / `soft`. on_disk: whether the set was available locally when the taxonomy was written.
SOURCES: dict[str, dict] = {
    "kadid10k": dict(name="KADID-10k", on_disk=True, label="exact type + level (25 x 5)", n=10125),
    "kadis700k": dict(name="KADIS-700k", on_disk="pristine only (140,000 refs + MATLAB operators)", label="exact by construction", n=0),
    "tid2013": dict(name="TID2013", on_disk=False, label="exact type + level (24 x 5)", n=3000, get="ponomarenko.info, ~900 MB"),
    "csiq": dict(name="CSIQ", on_disk=True, label="exact type + level (6 x 4-5)", n=866),
    "live_r2": dict(name="LIVE IQA release 2", on_disk=True, label="exact type, graded (5)", n=779),
    "live_md": dict(name="LIVE Multiply Distorted", on_disk=False, label="exact ordered pair (blur->JPEG, blur->noise)", n=405, get="live.ece.utexas.edu"),
    "mdid": dict(name="MDID", on_disk=False, label="exact recipe, 1-4 of 5 types", n=1600),
    "pipal": dict(name="PIPAL", on_disk=True, label="40 sub-types (journal Table 10, see PIPAL_SUBTYPES); val files are A<ref>_10_<code> with 40 distinct codes in 00-74, order against Table 10 unverified", n=1000, note="val split with Elo MOS"),
    "imagenet_c": dict(name="ImageNet-C operators", on_disk=False, label="exact by construction (15+4 x 5)", n=0, get="pip imagecorruptions / hendrycks code"),
    "dq495k": dict(name="DQ-495K (DepictQA-Wild)", on_disk=False, label="exact 35 sub-types x 5, <=2 mixed", n=495253, get="HF zhiyuanyou/DataDepictQA"),
    "koniq10k": dict(name="KonIQ-10k", on_disk=True, label="MOS only", n=10073),
    "koniqpp": dict(name="KonIQ++", on_disk=True, label="soft vote shares: blur / artifacts / colors / contrast / other", n=10073),
    "spaq": dict(name="SPAQ", on_disk=True, label="MOS + brightness, colorfulness, contrast, noisiness, sharpness (0-100)", n=11125),
    "clive": dict(name="LIVE Challenge", on_disk=True, label="MOS only (dominant-distortion vote not released)", n=1162),
    "flive": dict(name="FLIVE / PaQ-2-PiQ", on_disk=True, label="MOS only, picture + patch", n=39810),
    "seagull3k": dict(name="SEAGULL-3k", on_disk=False, label="per-ROI severity 0-5 for exposure, noise, blur, contrast, colorfulness, compression", n=968, get="github chencn2020/Seagull"),
    "vida_ugc": dict(name="ViDA-UGC", on_disk=False, label="human boxes, 10 UGC types", n=11534, get="project page"),
    "agiqa3k": dict(name="AGIQA-3K", on_disk=True, label="perception + alignment MOS", n=2982),
    "richhf18k": dict(name="RichHF-18K", on_disk=False, label="artifact heatmaps + 7 clauses", n=18000),
    "evalmuse40k": dict(name="EvalMuse-40K", on_disk=False, label="structure-problem labels (face / limb / palm ...)", n=40000),
}


@dataclass
class Leaf:
    id: str
    name: str
    family: str
    aliases: list[str]
    cues: str
    truth: dict[str, str] = field(default_factory=dict)
    soft: list[str] = field(default_factory=list)
    synth: str = "no"            # "kadis:<fn>" | "python" | "python:hard" | "no"
    directional: bool = False    # has an over / under direction worth stating
    note: str = ""


L = Leaf
LEAVES: list[Leaf] = [
    # ---------------------------------------------------------------- noise
    L("white_gaussian_noise", "white Gaussian noise", "noise",
      ["additive Gaussian noise", "white noise", "additive white Gaussian noise", "AWGN", "white Gaussian noise",
       "Gaussian noise", "Gaussian white noise", "Gaussian noise in RGB space", "WN"],
      "fine random speckle of equal strength everywhere, visible first in flat areas and shadows",
      truth={"kadid10k": "11", "tid2013": "1", "csiq": "AWGN", "live_r2": "wn", "imagenet_c": "gaussian_noise", "dq495k": "Gaussian noise in RGB space"},
      soft=["spaq:Noisiness", "koniqpp:artifacts", "seagull3k:noise"], synth="kadis:imnoisegauss"),
    L("chroma_noise", "colour-channel noise", "noise",
      ["white noise in color component", "white noise in color components", "additive noise in color components", "Gaussian noise in YCrCb space", "Gaussian noise (chromatic)", "chroma noise", "colour noise", "color noise"],
      "coloured speckle, magenta and green blotches, stronger in chroma than in luminance",
      truth={"kadid10k": "12", "tid2013": "2", "dq495k": "Gaussian noise in YCrCb space"}, synth="kadis:imnoisecolorcomp"),
    L("spatially_correlated_noise", "spatially correlated noise", "noise",
      ["spatially correlated noise", "correlated noise", "low-frequency noise", "blotchy noise"],
      "clumpy, blotchy grain with visible low-frequency structure", truth={"tid2013": "3", "dq495k": "Spatially correlated noise"}, synth="python"),
    L("masked_noise", "masked noise", "noise", ["masked noise"],
      "noise concentrated in textured regions and hidden in flat ones", truth={"tid2013": "4"}, synth="python:hard", note="TID2013 only"),
    L("high_frequency_noise", "high-frequency noise", "noise", ["high frequency noise", "high-frequency noise"],
      "very fine, almost pixel-level speckle without clumps", truth={"tid2013": "5"}, synth="python", note="TID2013 only"),
    L("impulse_noise", "impulse noise", "noise", ["impulse noise", "salt and pepper", "salt-and-pepper", "pepper noise", "salt noise", "bipolar noise"],
      "isolated black and white pixels scattered over the image", truth={"kadid10k": "13", "tid2013": "6", "imagenet_c": "impulse_noise", "dq495k": "Impulse noise"}, synth="kadis:imnoiseimpulse"),
    L("multiplicative_speckle_noise", "multiplicative (speckle) noise", "noise",
      ["multiplicative noise", "multiplicative Gaussian noise", "speckle noise", "speckle"],
      "grain whose strength scales with brightness: strongest in bright areas, faint in shadows",
      truth={"kadid10k": "14", "tid2013": "19", "imagenet_c": "speckle_noise", "dq495k": "Speckle noise"}, synth="kadis:imnoisemultiplicative"),
    L("shot_poisson_noise", "shot (Poisson) noise", "noise", ["shot noise", "Poisson noise", "photon noise"],
      "signal-dependent grain, heavier in dark regions of an under-lit photo", truth={"imagenet_c": "shot_noise", "dq495k": "Poisson noise"}, synth="python"),
    L("pink_noise", "pink (1/f) noise", "noise", ["pink noise", "additive pink Gaussian noise", "fnoise", "1/f noise"],
      "coarse, cloud-like grain with more energy at low frequencies", truth={"csiq": "fnoise"}, synth="python"),
    L("uniform_noise", "uniform noise", "noise", ["uniform noise", "uniform white noise", "uniform noise (chromatic)"],
      "even, flat-looking grain without the bell-shaped intensity of Gaussian noise", synth="python", note="BAPPS, NITS-IQA"),
    L("comfort_noise", "comfort noise", "noise", ["comfort noise"],
      "codec-synthesised fake grain or texture that replaces real detail", truth={"tid2013": "20"}, synth="no", note="TID2013, PIPAL"),
    L("sensor_grain", "sensor / low-light grain", "noise",
      ["grainy", "graininess", "grain", "noisiness", "film grain", "ISO noise", "low-light noise", "digital noise", "sensor noise", "high-ISO noise", "noisy"],
      "irregular luminance and colour grain from a real sensor, strongest in dark and shadow regions and at high ISO",
      soft=["spaq:Noisiness", "koniqpp:artifacts", "seagull3k:noise", "clive:Grainy", "vida_ugc:noise"], synth="kadis:imgrain (extra operator, unverified)",
      note="the authentic counterpart of the synthetic noise leaves; CID2013 graininess, LIVE-Qualcomm artifacts, 3DCC ISO / low-light noise"),
    L("pattern_noise_other", "other patterned noise", "noise",
      ["checkerboard artifact", "blue noise", "coloured noise", "colored noise", "perlin noise", "plasma noise", "sine wave pattern", "sparkles", "caustic refraction", "scanlines", "grid lines", "moire"],
      "regular or procedural patterns superimposed on the image", synth="python", note="BAPPS, ImageNet-C-bar, Q-Probe; rare in IQA sets"),
    # ---------------------------------------------------------------- blur
    L("gaussian_blur", "Gaussian blur", "blur", ["Gaussian blur", "Gaussian blurring", "gblur", "GB", "blurring via a Gaussian filter", "isotropic blur"],
      "uniform softening of every edge and texture over the whole image, no direction",
      truth={"kadid10k": "1", "tid2013": "8", "csiq": "BLUR", "live_r2": "gblur", "imagenet_c": "gaussian_blur", "dq495k": "Gaussian blur"},
      soft=["spaq:Sharpness", "koniqpp:blur", "seagull3k:blur"], synth="kadis:imblurgauss"),
    L("defocus_blur", "defocus (lens) blur", "blur",
      ["lens blur", "defocus blur", "out of focus", "out-of-focus", "out-of-focus blur", "misfocus", "near focus", "far focus", "soft focus", "focus error", "autofocus error", "shallow depth of field blur"],
      "disc-shaped softening with bright highlights spreading into circles; the focal plane may be elsewhere in the frame",
      truth={"kadid10k": "2", "imagenet_c": "defocus_blur", "dq495k": "Lens blur"},
      soft=["spaq:Sharpness", "koniqpp:blur", "seagull3k:blur", "vida_ugc:Out of focus blur", "clive:Blurry"], synth="kadis:imblurlens"),
    L("motion_blur", "motion blur", "blur",
      ["motion blur", "motion-induced blur", "camera shake", "handshake", "shake", "smear", "streaking", "MB", "stabilization", "object motion blur"],
      "directional streaking of edges and highlights along one axis; subject or whole frame smeared",
      truth={"kadid10k": "3", "imagenet_c": "motion_blur", "dq495k": "Motion blur"},
      soft=["spaq:Sharpness", "koniqpp:blur", "vida_ugc:Motion blur", "clive:Blurry"], synth="kadis:imblurmotion"),
    L("zoom_blur", "zoom blur", "blur", ["zoom blur", "radial blur"],
      "radial streaks from the centre outwards, sharp at the centre", truth={"imagenet_c": "zoom_blur", "dq495k": "Zoom blur"}, synth="python"),
    L("glass_blur", "glass blur", "blur", ["glass blur", "frosted glass"],
      "locally scrambled pixels, like viewing through frosted glass", truth={"imagenet_c": "glass_blur", "dq495k": "Glass blur"}, synth="python"),
    L("jitter", "pixel jitter", "blur", ["jitter", "jitter blur", "pixel jitter", "jittered"],
      "edges look doubled or torn by small random pixel displacements; fine texture turns ragged",
      truth={"kadid10k": "19", "dq495k": "Jitter blur"}, soft=["qground:jitter"], synth="kadis:imjitter", note="KADID files it under spatial"),
    L("smoothing_filter", "edge-preserving or mean smoothing", "blur", ["bilateral filter", "bilateral filtering", "mean filtering", "mean filter", "median filter", "box blur", "surface blur"],
      "textures wiped flat while strong edges stay sharp; a painted or plastic look", synth="python", note="BAPPS, PIPAL"),
    L("downsampling_reconstruction", "downsampling and reconstruction", "blur",
      ["sparse sampling and reconstruction", "down-sampling blur", "downsampling", "interpolation method", "interpolation", "upscaled", "low resolution", "upsampling", "bicubic upscaling", "resolution loss"],
      "soft, slightly blocky or staircase edges from an image that was shrunk and enlarged again",
      truth={"tid2013": "24", "pipal": "SR: interpolation"}, soft=["vida_ugc:Low clarity"], synth="python"),
    L("denoising_oversmoothing", "denoising over-smoothing", "blur",
      ["image denoising", "denoise", "denoising", "over-smoothing", "oversmoothed", "texture loss", "waxy", "plastic skin"],
      "fine texture and grain removed together, leaving smooth patches and faint residual blotches",
      truth={"kadid10k": "15", "tid2013": "9", "pipal": "denoising"}, synth="kadis:imdenoise (needs a denoiser)"),
    # ---------------------------------------------------------------- compression
    L("jpeg", "JPEG compression", "compression",
      ["JPEG", "JPEG compression", "baseline JPEG", "jpeg blocking", "blocking artifacts", "blocking", "blockiness", "8x8 blocks", "macroblocking", "compression artifact", "compression errors", "mosquito noise", "ringing around edges"],
      "8x8 block edges in smooth gradients, ringing and mosquito noise around sharp edges, colour bleeding on red and blue detail",
      truth={"kadid10k": "10", "tid2013": "10", "csiq": "JPEG", "live_r2": "jpeg", "imagenet_c": "jpeg_compression", "dq495k": "JPEG"},
      soft=["koniqpp:artifacts", "seagull3k:compression", "vida_ugc:Blocking artifacts", "clive:compression errors"], synth="kadis:imcompressjpeg"),
    L("jpeg2000", "JPEG 2000 compression", "compression",
      ["JPEG2000", "JPEG 2000", "jp2k", "J2K", "wavelet compression", "wavelet ringing"],
      "smeared, washed-out fine texture and soft ringing halos along edges, no block grid",
      truth={"kadid10k": "9", "tid2013": "11", "csiq": "jpeg2000", "live_r2": "jp2k", "dq495k": "JPEG 2000"},
      soft=["vida_ugc:Edge ringing effect"], synth="kadis:imcompressjp2k (needs openjpeg)"),
    L("modern_codec", "modern codec intra coding", "compression",
      ["HEVC", "H.265", "H.264", "AVC", "VP9", "AV1", "VVC intra", "BPG", "JPEG XL", "AVIF", "HEIC", "WebP", "JPEG-XT", "JPEG XT", "video codec", "transcoding"],
      "softening and banding in gradients, blurred texture, occasional block-edge seams larger than 8 px",
      synth="python (PIL WebP / AVIF plugins, ffmpeg for HEVC)", note="CID22, JPEG AIC-3, CCT, CVIQ, NITS-IQA, KonJND-1k"),
    L("learned_codec", "learned (neural) codec", "compression", ["JPEG AI", "learned codec", "neural codec", "GAN-based compression", "learned image compression"],
      "plausible but synthesised texture, slightly painted look, loss of small text and fine repetitive patterns",
      truth={"pipal": "NTIRE 2022 GAN-based compression"}, synth="no", note="EPFL JPEG AI set, AIC-3 2025, NTIRE 2022 PIPAL extension"),
    L("color_quantization_dither", "colour quantization (palette reduction)", "compression",
      ["color quantization", "colour quantization", "image color quantization with dither", "CQD", "palette reduction", "dithering", "dithered", "color quantization using histogram equalization", "color quantization using histogram median", "color quantization using OTSU method", "indexed colour"],
      "flat colour patches or visible dither speckle instead of smooth gradients; few distinct colours",
      truth={"kadid10k": "6", "tid2013": "22", "dq495k": "Color quantization using OTSU method"}, synth="kadis:imcolorquantize", note="KADID files it under colour, DQ-495K under quantize"),
    L("quantization_posterization", "grey-level quantization (posterization, banding)", "compression",
      ["quantization", "quantization noise", "posterization", "posterize", "banding", "contouring", "false contours", "bit-depth reduction"],
      "smooth gradients broken into visible steps or bands; flat terraces in sky and skin",
      truth={"kadid10k": "22", "tid2013": "7"}, synth="kadis:imnoisequantize", note="KADID files #22 under spatial, TID #7 under noise"),
    L("compression_of_noisy_image", "lossy compression of a noisy image", "compression", ["lossy compression of noisy images", "compressed noise"],
      "noise turned into blotchy block-shaped patches by the codec", truth={"tid2013": "21"}, synth="python (noise then JPEG)", note="TID2013 only; a two-stage mixture"),
    L("screen_content_codec", "screen-content coding", "compression", ["HEVC-SCC", "screen content compression", "layer-segmentation-based compression", "LSC"],
      "smearing of text strokes and thin lines, colour bleeding on sharp graphics", synth="no", note="SIQAD, SCID, CCT; out of photographic scope"),
    # ---------------------------------------------------------------- transmission / structural
    L("channel_bit_errors", "transmission (channel) errors", "transmission",
      ["fast fading", "fastfading", "fast-fading channel errors", "JPEG transmission errors", "JPEG2000 transmission errors", "transmission error", "transmission errors", "bit errors", "packet loss", "wireless channel", "Rayleigh channel", "transmission glitch", "corrupted blocks"],
      "localised smeared or shifted blocks, missing stripes, wrong-coloured tiles where the bitstream was damaged",
      truth={"tid2013": "12/13", "live_r2": "fastfading"}, synth="python:hard", note="also WIQ, MCL-3D, ESPL; Q-Bench 'transmission error'"),
    L("local_block_distortion", "local block-wise distortion", "transmission",
      ["local block-wise distortions", "local block-wise distortions of different intensity", "color block", "color blocks", "colour block", "colour blocks", "block intensity shift", "misplaced blocks", "solid blocks"],
      "a few flat, wrongly coloured or mis-intensity rectangles pasted over the picture",
      truth={"kadid10k": "23", "tid2013": "15"}, synth="kadis:imcolorblock"),
    L("non_eccentricity_patch", "non-eccentricity patch displacement", "transmission",
      ["non-eccentricity patch", "non eccentricity pattern noise", "non-eccentricity", "patch displacement", "displaced patches", "shuffled patches"],
      "small patches copied to nearby positions, so textures repeat and edges break in places",
      truth={"kadid10k": "20", "tid2013": "14"}, synth="kadis:imnoneccentricity", note="also PieAPP"),
    L("ghosting", "ghosting / double image", "transmission", ["ghosting", "double image", "ghost image", "misregistration", "echo"],
      "a faint shifted copy of edges and objects", synth="python", note="BAPPS; multi-exposure fusion ghosting in HDR sets"),
    L("stitching_projection", "stitching and projection artefacts", "transmission",
      ["stitching", "stitching seam", "projection distortion", "brightness discontinuities", "seam"],
      "visible seams, misaligned edges or brightness steps between stitched views", synth="no", note="360-degree sets (ISIQA, CROSS, JUFE, IQA-ODI); out of scope"),
    L("rendering_artifacts", "rendering artefacts", "transmission",
      ["rendering distortion", "DIBR", "hole filling", "floaters", "novel view synthesis artifacts", "avatar encoding artifacts", "disparity error"],
      "holes, smeared background behind objects, floating blobs, warped geometry from a renderer", synth="no", note="MCL-3D, NVS-NAR-IQA, LIVE-Meta avatar; out of scope"),
    # ---------------------------------------------------------------- colour
    L("saturation_change", "colour saturation change", "color",
      ["color saturation", "colour saturation", "change of color saturation", "color saturation 1", "color saturation 2", "saturation", "saturate", "saturated", "oversaturated", "over-saturated", "undersaturated", "under-saturated", "desaturated", "desaturate", "CSC", "colorfulness", "colourfulness", "color vividity", "vivid", "washed-out colours", "muted colours", "color removal", "greyscale", "grayscale"],
      "colours too vivid (neon skin, bleeding reds) or too weak (greyish, muted) relative to a natural look",
      truth={"kadid10k": "7/8", "tid2013": "18", "imagenet_c": "saturate", "dq495k": "Saturate tuning in HSV space"},
      soft=["spaq:Colorfulness", "koniqpp:colors", "seagull3k:colorfulness"], synth="kadis:imcolorsaturate", directional=True),
    L("color_shift_cast", "colour shift / cast", "color",
      ["color shift", "colour shift", "color cast", "colour cast", "tint", "white balance error", "wrong white balance", "color temperature", "yellow cast", "blue cast", "green cast", "magenta cast", "hue shift"],
      "a uniform tint over the whole picture: whites and greys lean towards one hue",
      truth={"kadid10k": "5"}, soft=["koniqpp:colors"], synth="kadis:imcolorshift", note="BAPPS color shift; RealUWIQ color cast"),
    L("chromatic_aberration", "chromatic aberration / colour fringing", "color",
      ["chromatic aberration", "chromatic aberrations", "color fringing", "colour fringing", "purple fringing", "lateral chromatic aberration", "colour fringes"],
      "coloured (purple, green, red-cyan) fringes along high-contrast edges, stronger towards the frame corners",
      truth={"tid2013": "23"}, soft=["koniqpp:colors"], synth="python"),
    L("color_diffusion", "colour diffusion", "color", ["color diffusion", "colour diffusion", "chroma blur", "chroma bleeding", "colour bleeding", "color bleeding"],
      "colour spreads past the edges of objects while luminance edges stay sharp", truth={"kadid10k": "4"}, synth="kadis:imcolordiffuse", note="KADID only"),
    L("gamut_mapping", "gamut mapping", "color", ["gamut mapping", "gamut clipping", "out-of-gamut"],
      "saturated colours clipped or compressed, hue shifts in the most vivid regions", synth="no", note="CID:IQ only"),
    # ---------------------------------------------------------------- tone
    L("overexposure_brighten", "over-exposure / brightening", "tone",
      ["brighten", "brightening", "overexposed", "over-exposed", "overexposure", "over-exposure", "over exposure", "blown highlights", "clipped highlights", "too bright", "brightness shift", "brightness shift in HSV space", "brightness shift in RGB space", "gamma brightness tuning", "flash", "washed out", "high key"],
      "whites with no detail, pale skin and sky, lifted shadows; the histogram piles up at the right",
      truth={"kadid10k": "16", "imagenet_c": "brightness", "dq495k": "Brighten"},
      soft=["spaq:Brightness", "seagull3k:exposure", "clive:Overexposed", "vida_ugc:Overexposure", "qground:overexposure"], synth="kadis:imbrighten", directional=True),
    L("underexposure_darken", "under-exposure / darkening", "tone",
      ["darken", "darkening", "underexposed", "under-exposed", "underexposure", "under-exposure", "under exposure", "too dark", "low light", "low-light", "dim", "crushed shadows", "blocked shadows", "poor lighting", "night", "shadow"],
      "blacks with no detail, dark muddy midtones, colours drained; the histogram piles up at the left",
      truth={"kadid10k": "17", "dq495k": "Darken"},
      soft=["spaq:Brightness", "seagull3k:exposure", "clive:Underexposed", "vida_ugc:Underexposure", "qground:low light"], synth="kadis:imdarken", directional=True),
    L("mean_shift", "mean (intensity) shift", "tone", ["mean shift", "mean shift (intensity shift)", "intensity shift", "lightness shift", "mean shifting", "offset"],
      "the whole image lifted or lowered in brightness without clipping; blacks become grey or whites become grey",
      truth={"kadid10k": "18", "tid2013": "16"}, synth="kadis:immeanshift", note="BAPPS lightness shift; CCID2014"),
    L("contrast_change", "contrast change", "tone",
      ["contrast change", "contrast", "global contrast decrements", "low contrast", "high contrast", "contrast strengthen", "contrast weaken", "contrast tuning by scaling", "contrast tuning by stretching", "CC", "flat", "washed-out", "harsh contrast", "gamma transfer", "tone curve", "s-curve", "dynamic range compression"],
      "tones squeezed towards grey (flat, hazy look) or stretched apart (harsh, clipped look)",
      truth={"kadid10k": "25", "tid2013": "17", "csiq": "contrast", "imagenet_c": "contrast", "dq495k": "Contrast tuning by scaling"},
      soft=["spaq:Contrast", "koniqpp:contrast", "seagull3k:contrast"], synth="kadis:imcontrastc", directional=True, note="CCID2014 curve families, CUID, SIQAD/SCID CC"),
    L("oversharpening", "over-sharpening", "tone",
      ["high sharpen", "over-sharpen", "oversharpen", "over-sharpened", "oversharpened", "sharpening halos", "unsharp mask", "edge halos", "sharpening artifacts", "overshoot"],
      "bright and dark halos hugging every edge, crunchy exaggerated texture, amplified noise",
      truth={"kadid10k": "24", "dq495k": "Over-sharpen"}, soft=["koniqpp:contrast"], synth="kadis:imsharpenHi", note="DRIQ 'sharpness'; KonIQ++ files sharpness under contrast"),
    L("uneven_illumination", "uneven illumination", "tone",
      ["uneven illumination", "uneven lighting", "vignetting", "vignette", "lens flare", "flare", "glare", "harsh lighting", "backlit", "backlighting", "multi-illumination", "hot spot", "light fall-off"],
      "one part of the frame much brighter or darker than the rest, dark corners, veiling glare or flare blobs",
      synth="python (vignetting, flare)", note="authentic prose only: RealUWIQ, Q-Ponder, 3DCC flash / shadow; JUFE brightness discontinuities"),
    L("tone_mapping", "tone mapping / HDR processing", "tone", ["tone mapping", "tone-mapped", "TMO", "HDR look", "multi-exposure fusion", "MEF", "halo artifacts", "local tone mapping"],
      "flattened global contrast with exaggerated local detail, halos around skylines, unnatural greyish highlights",
      synth="no", note="TMID, ESPL-LIVE HDR, LIVE-TMHDR; HDR only"),
    # ---------------------------------------------------------------- spatial
    L("pixelation", "pixelation", "spatial", ["pixelate", "pixelation", "pixelated", "mosaic", "pixelate mosaic", "blocky upscaling", "big pixels"],
      "the image is made of visibly enlarged square pixels; edges become staircases",
      truth={"kadid10k": "21", "imagenet_c": "pixelate", "dq495k": "Pixelate"}, synth="kadis:impixelate"),
    L("aliasing_jaggies", "aliasing / jagged edges", "spatial", ["aliasing", "edge aliasing", "edge aliasing effect", "jaggies", "jagged edges", "staircase edges", "stair-stepping", "interlacing", "combing", "nearest-neighbour interpolation"],
      "diagonal edges and thin lines broken into steps; fine patterns show moire",
      soft=["vida_ugc:Edge aliasing effect"], synth="python", note="ESPL interpolation, LIVE Livestream aliasing / interlacing, SR jaggies"),
    L("geometric_warp", "geometric warp", "spatial",
      ["shifting", "translation", "affine warp", "homography", "linear warping", "cubic warping", "spatial warping", "elastic transform", "elastic", "rotation", "rotate", "tilt", "scale", "shear", "lens distortion", "barrel distortion", "pincushion", "slant-line distortion", "skew"],
      "straight lines bowed or tilted, content shifted or stretched relative to where it should be",
      truth={"imagenet_c": "elastic_transform"}, synth="python", note="BAPPS, PIPAL spatial warping, ImageNet-P, DistortBench rotation, Colourlab geometric set"),
    L("occlusion", "occlusion", "spatial", ["occlusion", "occluded", "obstruction", "finger over lens", "blocked view"],
      "part of the subject hidden by an object, a finger or a shadow", synth="python", note="3DCC; GFIQA prose"),
    # ---------------------------------------------------------------- environment
    L("haze_fog", "haze / fog", "environment", ["haze", "hazy", "fog", "foggy", "fog 3D", "atmospheric haze", "smog", "mist", "residual haze", "veiling"],
      "low contrast and whitish veil that grows with distance; far objects fade to grey",
      truth={"imagenet_c": "fog"}, synth="python (scattering model)", note="DHQ real haze, SHRQ synthetic, Q-Debias fog"),
    L("weather_particles", "rain, snow, frost, spatter", "environment", ["snow", "frost", "spatter", "rain", "rain streaks", "raindrops", "water drops", "droplets on lens", "dirt on lens"],
      "streaks or flakes over the scene, drops or smudges on the lens, frost patterns",
      truth={"imagenet_c": "snow/frost/spatter"}, synth="python", note="IVIPC-DQA authentic rain; none of the classic IQA sets"),
    # ---------------------------------------------------------------- processing
    L("super_resolution_artifacts", "super-resolution artefacts", "processing",
      ["super-resolution", "super resolution", "SR artifacts", "SR with kernel mismatch", "PSNR-oriented SR", "traditional SR", "upscaling artifacts", "upscaler", "enhanced resolution"],
      "over-smooth or over-sharp recovered detail, ringing along edges, repeated or invented texture, jagged diagonals",
      truth={"pipal": "SR sub-types"}, soft=["koniqpp:artifacts"], synth="no", note="PIPAL, QADS, Ma17, RealSRQ, ISRGen-QA, BAPPS"),
    L("restoration_artifacts", "restoration artefacts", "processing",
      ["deblurring artifacts", "deblurred", "dehazing", "dehazed", "over-enhancement", "deraining", "de-rained", "residual rain", "low-light enhancement", "enhanced", "noise amplification", "frame interpolation", "colorization", "inpainting", "reconstruction artifacts", "mixture restoration"],
      "residue of the original degradation plus new problems: ringing, halos, amplified noise, colour shifts, smeared structure",
      truth={"pipal": "mixture restoration"}, synth="no", note="BAPPS real-algorithm split, PieAPP, DHQ/SHRQ, IVIPC-DQA, LIEQ/DSLR/MLE"),
    L("retouching_filter", "retouching / filter", "processing",
      ["retouching", "retouched", "filter", "filters", "instagram filter", "beautification", "beauty filter", "skin smoothing", "HDR effect", "surreal", "grunge", "over-processed", "heavily edited", "stylized"],
      "deliberate global edits: boosted saturation or contrast, smoothed skin, colour grading, faux-HDR look",
      synth="python (recipes)", note="DRIQ, LIVE-ShareChat filters, ESPL-LIVE HDR post-processing; often intentional, see intentional_effect"),
    # ---------------------------------------------------------------- generative
    L("generative_structure_artifacts", "generative structure artefacts", "generative",
      ["AI artifacts", "distorted hands", "extra fingers", "multi-finger", "missing limbs", "excess limbs", "extra limbs", "distorted faces", "distorted bodies", "merged faces", "nonsensical text", "garbled text", "unreal structures", "unrealistic structures", "unreasonable combinations", "confusing geometry", "impossible geometry", "implausible", "nonsensical representations", "deepfake look", "unnatural proportions"],
      "anatomy, text or objects that are physically impossible or incoherent even though the pixels look clean",
      soft=["agiqa3k:perception MOS", "richhf18k:artifact heatmap", "evalmuse40k:structure labels"], synth="no",
      note="AGIQA-3K, AIGCIQA2023, PKU-I2IQA, AIGIQA-20K, AGIN rationality factors, A-Bench, RichHF-18K, EvalMuse-40K"),
    L("generative_texture_artifacts", "generative texture artefacts", "generative",
      ["GAN artifacts", "GAN-based", "texture hallucination", "hallucinated texture", "fake detail", "fake texture", "checkerboard pattern", "unnatural textures", "irregular textures", "generative blur", "low completion", "plastic look", "painterly", "oil-painting look", "synthetic texture"],
      "texture that is sharp but wrong: repeating patterns, fabric-like skin, invented fine detail, painterly smoothing",
      truth={"pipal": "GAN-based SR / restoration"}, soft=["agiqa3k:perception MOS"], synth="no", note="PIPAL 19 GAN algorithms + NTIRE 2022, BAPPS CNN autoencoders, ISRGen-QA diffusion / flow SR, A-Bench generative blur"),
    # ---------------------------------------------------------------- null
    L("none", "no distortion", "null", ["no distortion", "no apparent distortion", "pristine", "clean", "undistorted", "null", "no visible defects", "artifact-free", "nothing wrong", "no visible distortion", "free of distortion"],
      "nothing to fix: detail, tone, colour and sharpness all consistent with a well-made photograph",
      truth={"kadid10k": "reference images", "kadis700k": "pristine", "koniqpp": "all vote shares < 0.1"}, synth="n/a"),
    L("intentional_effect", "intentional effect", "null",
      ["bokeh", "shallow depth of field", "film grain look", "black and white", "monochrome", "long exposure", "light trails", "silhouette", "high-key", "low-key", "vintage look", "soft-focus portrait", "panning shot", "selective focus", "artistic blur", "motion blur as effect", "vignette as style"],
      "something that resembles a distortion but is a deliberate photographic or stylistic choice; the rationale should say so and not penalise it",
      synth="n/a", note="PaQ-2-PiQ flags bokeh and film grain as intentional; LIVE-ShareChat filters; no dataset labels this today"),
]

LEAF_BY_ID: dict[str, Leaf] = {l.id: l for l in LEAVES}
assert len(LEAF_BY_ID) == len(LEAVES), "duplicate leaf id"
for _l in LEAVES:
    assert _l.family in FAMILIES, _l.id

# Words that name a family without committing to a leaf.
FAMILY_ALIASES: dict[str, list[str]] = {
    "noise": ["noise", "noisy", "grainy"],
    "blur": ["blur", "blurry", "blurred", "blurs", "blurriness", "soft", "unsharp", "lack of sharpness", "low clarity", "sharpness", "not sharp", "lacks detail", "fuzzy"],
    "compression": ["compression", "compressed", "codec", "artifacts", "artefacts", "artifact", "ringing", "ringing artifacts"],
    "transmission": ["transmission", "corrupted", "glitch"],
    "color": ["color", "colour", "colors", "colours", "color distortion", "colour distortion"],
    "tone": ["exposure", "brightness", "lightness", "luminance", "lighting", "illumination", "tone", "tonal"],
    "spatial": ["geometric", "spatial distortion", "distorted geometry"],
    "environment": ["weather", "atmospheric"],
    "processing": ["over-processed", "processing artifacts", "enhancement artifacts", "restoration"],
    "generative": ["generative", "AI-generated artifacts", "synthetic-looking"],
    "null": ["no issues", "fine", "good quality"],
}

# ------------------------------------------------------------------ external vocabularies -> leaves
KADID_TO_LEAF: dict[int, str] = {
    1: "gaussian_blur", 2: "defocus_blur", 3: "motion_blur", 4: "color_diffusion", 5: "color_shift_cast",
    6: "color_quantization_dither", 7: "saturation_change", 8: "saturation_change", 9: "jpeg2000", 10: "jpeg",
    11: "white_gaussian_noise", 12: "chroma_noise", 13: "impulse_noise", 14: "multiplicative_speckle_noise",
    15: "denoising_oversmoothing", 16: "overexposure_brighten", 17: "underexposure_darken", 18: "mean_shift",
    19: "jitter", 20: "non_eccentricity_patch", 21: "pixelation", 22: "quantization_posterization",
    23: "local_block_distortion", 24: "oversharpening", 25: "contrast_change",
}
TID2013_NAMES: dict[int, str] = {
    1: "Additive Gaussian noise", 2: "Additive noise in color components is more intensive than additive noise in the luminance component",
    3: "Spatially correlated noise", 4: "Masked noise", 5: "High frequency noise", 6: "Impulse noise", 7: "Quantization noise",
    8: "Gaussian blur", 9: "Image denoising", 10: "JPEG compression", 11: "JPEG2000 compression", 12: "JPEG transmission errors",
    13: "JPEG2000 transmission errors", 14: "Non eccentricity pattern noise", 15: "Local block-wise distortions of different intensity",
    16: "Mean shift (intensity shift)", 17: "Contrast change", 18: "Change of color saturation", 19: "Multiplicative Gaussian noise",
    20: "Comfort noise", 21: "Lossy compression of noisy images", 22: "Image color quantization with dither", 23: "Chromatic aberrations",
    24: "Sparse sampling and reconstruction",
}
TID2013_TO_LEAF: dict[int, str] = {
    1: "white_gaussian_noise", 2: "chroma_noise", 3: "spatially_correlated_noise", 4: "masked_noise", 5: "high_frequency_noise",
    6: "impulse_noise", 7: "quantization_posterization", 8: "gaussian_blur", 9: "denoising_oversmoothing", 10: "jpeg", 11: "jpeg2000",
    12: "channel_bit_errors", 13: "channel_bit_errors", 14: "non_eccentricity_patch", 15: "local_block_distortion", 16: "mean_shift",
    17: "contrast_change", 18: "saturation_change", 19: "multiplicative_speckle_noise", 20: "comfort_noise", 21: "compression_of_noisy_image",
    22: "color_quantization_dither", 23: "chromatic_aberration", 24: "downsampling_reconstruction",
}
CSIQ_TO_LEAF = {"AWGN": "white_gaussian_noise", "BLUR": "gaussian_blur", "contrast": "contrast_change", "fnoise": "pink_noise", "JPEG": "jpeg", "jpeg2000": "jpeg2000"}
LIVE_TO_LEAF = {"jp2k": "jpeg2000", "jpeg": "jpeg", "wn": "white_gaussian_noise", "gblur": "gaussian_blur", "fastfading": "channel_bit_errors"}
LIVE_MD_CHAINS = {"part1": ["gaussian_blur", "jpeg"], "part2": ["gaussian_blur", "white_gaussian_noise"]}
MDID_RECIPE = {"acquisition": ["gaussian_blur", "contrast_change"], "transmission": ["jpeg", "jpeg2000"], "display": ["white_gaussian_noise"]}
IMAGENET_C_TO_LEAF = {
    "gaussian_noise": "white_gaussian_noise", "shot_noise": "shot_poisson_noise", "impulse_noise": "impulse_noise",
    "defocus_blur": "defocus_blur", "glass_blur": "glass_blur", "motion_blur": "motion_blur", "zoom_blur": "zoom_blur",
    "snow": "weather_particles", "frost": "weather_particles", "fog": "haze_fog", "brightness": "overexposure_brighten",
    "contrast": "contrast_change", "elastic_transform": "geometric_warp", "pixelate": "pixelation", "jpeg_compression": "jpeg",
    "speckle_noise": "multiplicative_speckle_noise", "gaussian_blur": "gaussian_blur", "spatter": "weather_particles", "saturate": "saturation_change",
}
DQ495K_TO_LEAF = {
    "Gaussian blur": "gaussian_blur", "Motion blur": "motion_blur", "Glass blur": "glass_blur", "Lens blur": "defocus_blur", "Zoom blur": "zoom_blur", "Jitter blur": "jitter",
    "Gaussian noise in RGB space": "white_gaussian_noise", "Gaussian noise in YCrCb space": "chroma_noise", "Speckle noise": "multiplicative_speckle_noise",
    "Spatially correlated noise": "spatially_correlated_noise", "Poisson noise": "shot_poisson_noise", "Impulse noise": "impulse_noise",
    "JPEG": "jpeg", "JPEG 2000": "jpeg2000",
    "Brighten": "overexposure_brighten", "Darken": "underexposure_darken",
    "Contrast Strengthen": "contrast_change", "Contrast Weaken": "contrast_change",
    "Saturate Strengthen": "saturation_change", "Saturate Weaken": "saturation_change",
    "Over-sharpen": "oversharpening", "Pixelate": "pixelation",
    "Quantize": "color_quantization_dither",
}
# PIPAL journal version (arXiv 2011.15002), Appendix Table 10: the 40 sub-types in table order -> leaf.
# Our NTIRE validation files are named A<ref>_10_<code>; the 1,000 files carry 40 distinct codes spread over 00-74. Whether those codes index this table is NOT verified.
PIPAL_SUBTYPES: dict[int, tuple[str, str]] = {
    1: ("Median filter denoising (of salt-and-pepper noise)", "denoising_oversmoothing"), 2: ("Linear motion blur", "motion_blur"),
    3: ("JPEG and JPEG 2000", "jpeg"), 4: ("Color quantization (multithresh)", "color_quantization_dither"), 5: ("Gaussian noise", "white_gaussian_noise"),
    6: ("Gaussian blur", "gaussian_blur"), 7: ("Bilateral filtering", "smoothing_filter"), 8: ("Spatial warping", "geometric_warp"), 9: ("Comfort noise", "comfort_noise"),
    10: ("Interpolation (bicubic x2, x3)", "downsampling_reconstruction"), 11: ("A+ SR", "super_resolution_artifacts"), 12: ("YY SR", "super_resolution_artifacts"),
    13: ("TSG SR", "super_resolution_artifacts"), 14: ("YWHM SR", "super_resolution_artifacts"), 15: ("SRCNN", "super_resolution_artifacts"), 16: ("FSRCNN", "super_resolution_artifacts"),
    17: ("VDSR", "super_resolution_artifacts"), 18: ("EDSR", "super_resolution_artifacts"), 19: ("RCAN", "super_resolution_artifacts"), 20: ("SFTMD, kernel mismatch", "super_resolution_artifacts"),
    21: ("EnhanceNet", "generative_texture_artifacts"), 22: ("SRGAN", "generative_texture_artifacts"), 23: ("SFTGAN", "generative_texture_artifacts"), 24: ("ESRGAN", "generative_texture_artifacts"),
    25: ("BOE", "generative_texture_artifacts"), 26: ("EPSR", "generative_texture_artifacts"), 27: ("PESR", "generative_texture_artifacts"), 28: ("EUSR", "generative_texture_artifacts"),
    29: ("MCML", "generative_texture_artifacts"), 30: ("RankSRGAN", "generative_texture_artifacts"), 31: ("DnCNN denoising", "denoising_oversmoothing"), 32: ("FFDNet denoising", "denoising_oversmoothing"),
    33: ("TWSC denoising", "denoising_oversmoothing"), 34: ("BM3D denoising", "denoising_oversmoothing"), 35: ("ARCNN JPEG artifact removal", "restoration_artifacts"),
    36: ("BM3D + EDSR", "restoration_artifacts"), 37: ("DnCNN + EDSR", "restoration_artifacts"), 38: ("ARCNN + EDSR", "restoration_artifacts"),
    39: ("noise + EDSR", "restoration_artifacts"), 40: ("noise + ESRGAN", "generative_texture_artifacts"),
}
# Authentic / attribute vocabularies. Values are (family, candidate leaves, meaning of the label).
KONIQPP_CLASSES = {
    "blur": ("blur", ["gaussian_blur", "defocus_blur", "motion_blur"], "any low-pass degradation: lens, motion, Gaussian"),
    "artifacts": (None, ["jpeg", "super_resolution_artifacts", "sensor_grain", "white_gaussian_noise"], "compression and super-resolution artifacts, noise and grain"),
    "colors": ("color", ["saturation_change", "color_shift_cast", "chromatic_aberration"], "over/under-saturation, colour fringing"),
    "contrast": ("tone", ["contrast_change", "oversharpening"], "global or local contrast problems, including sharpness"),
    "other": (None, [], "anything else"),
}
SPAQ_ATTRIBUTES = {
    "Brightness": ("tone", ["overexposure_brighten", "underexposure_darken"], "low = under-exposed, high = over-exposed"),
    "Colorfulness": ("color", ["saturation_change"], "low = desaturated, high = over-saturated"),
    "Contrast": ("tone", ["contrast_change"], "low = flat, high = harsh"),
    "Noisiness": ("noise", ["sensor_grain", "white_gaussian_noise"], "high = noisy"),
    "Sharpness": ("blur", ["defocus_blur", "motion_blur", "gaussian_blur", "downsampling_reconstruction"], "low = blurred"),
}
SEAGULL3K_TO_LEAF = {"exposure": ["overexposure_brighten", "underexposure_darken"], "noise": ["sensor_grain"], "blur": ["defocus_blur", "motion_blur", "gaussian_blur"],
                     "contrast": ["contrast_change"], "colorfulness": ["saturation_change"], "compression": ["jpeg"]}
VIDA_UGC_TO_LEAF = {
    "Blocking artifacts": "jpeg", "Edge aliasing effect": "aliasing_jaggies", "Edge ringing effect": "jpeg2000", "noise": "sensor_grain",
    "Meaningless solid color": None, "Overexposure": "overexposure_brighten", "Underexposure": "underexposure_darken",
    "Low clarity": "downsampling_reconstruction", "Motion blur": "motion_blur", "Out of focus blur": "defocus_blur",
}
QBENCH_TO_LEAF = {
    "lens blur (out-of-focus)": "defocus_blur", "motion blur": "motion_blur", "zoom blur": "zoom_blur", "gaussian blur": "gaussian_blur", "glass blur": "glass_blur",
    "gaussian noise": "white_gaussian_noise", "speckle noise": "multiplicative_speckle_noise", "pepper noise": "impulse_noise",
    "compression artifact": "jpeg", "transmission error": "channel_bit_errors", "under-exposure": "underexposure_darken", "over-exposure": "overexposure_brighten",
}
CLIVE_VOTE_TO_LEAF = {"Blurry": ["defocus_blur", "motion_blur"], "Grainy": ["sensor_grain"], "Overexposed": ["overexposure_brighten"], "Underexposed": ["underexposure_darken"], "No apparent distortion": ["none"]}

# Severity vocabularies found in the literature (the field has not converged) and the one proposed for this dataset.
SEVERITY_SCALES = {
    "KADID-10k / TID2013": "levels 1-5, no words",
    "DQ-495K, Q-Insight": ["slight", "moderate", "obvious", "serious", "catastrophic"],
    "AgenticIQA": ["none", "slight", "moderate", "severe", "extreme"],
    "Q-Ponder": ["slight", "moderate", "noticeable", "severe", "extreme"],
    "Refine-IQA": ["slight", "just noticeable", "relatively obvious", "severe", "very severe"],
    "DistortBench": ["very mild", "mild", "moderate", "strong", "very strong"],
    "DepictQA v1": ["undistorted", "mild", "severe"],
    "SEAGULL-3k": "numeric 0 (extreme) to 5 (non-existent)",
    "COT-IQA today (distortions.LEVEL_SEVERITY)": ["slight", "moderate", "moderate", "strong", "severe"],
}
PROPOSED_SEVERITY = ["none", "slight", "moderate", "strong", "severe", "extreme"]  # KADID level k -> PROPOSED_SEVERITY[k]

# ------------------------------------------------------------------ helpers

def _norm(s: str) -> str:
    s = s.lower().replace("-", " ").replace("_", " ").replace("/", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_ALIAS_INDEX: list[tuple[str, str, str]] = []  # (normalized alias, kind, target) sorted longest first
for _l in LEAVES:
    for _a in [_l.name, *_l.aliases]:
        _ALIAS_INDEX.append((_norm(_a), "leaf", _l.id))
for _f, _as in FAMILY_ALIASES.items():
    for _a in _as:
        _ALIAS_INDEX.append((_norm(_a), "family", _f))
_ALIAS_INDEX.sort(key=lambda t: -len(t[0]))


def canonical(text: str) -> tuple[str, str] | None:
    """Map free text (a distortion name or a short phrase) to ("leaf", id) or ("family", name); None if nothing matches.
    Longest alias wins, so "gaussian noise" beats the family word "noise" and "jitter blur" beats "blur"."""
    t = f" {_norm(text)} "
    for alias, kind, target in _ALIAS_INDEX:
        if not alias:
            continue
        if f" {alias} " in t:
            return kind, target
    return None


def family_of(leaf_id: str) -> str:
    return LEAF_BY_ID[leaf_id].family


def leaves_in(family: str) -> list[Leaf]:
    return [l for l in LEAVES if l.family == family]


def coverage() -> list[dict]:
    rows = []
    for l in LEAVES:
        on_disk = sorted(k for k in l.truth if SOURCES.get(k, {}).get("on_disk") is True)
        to_get = sorted(k for k in l.truth if k in SOURCES and SOURCES[k]["on_disk"] is not True)
        rows.append(dict(id=l.id, name=l.name, family=l.family, truth_on_disk=on_disk, truth_to_get=to_get,
                         soft=l.soft, synth=l.synth, directional=l.directional, aliases=l.aliases, note=l.note))
    return rows


def summary() -> dict:
    rows = coverage()
    return {
        "families": len(FAMILIES), "leaves": len(LEAVES),
        "exact_truth_on_disk": sum(bool(r["truth_on_disk"]) for r in rows),
        "exact_truth_after_download": sum(bool(r["truth_on_disk"] or r["truth_to_get"]) for r in rows),
        "soft_authentic_labels": sum(bool(r["soft"]) for r in rows),
        "synthesizable_now": sum(r["synth"].startswith(("kadis", "python")) and ":hard" not in r["synth"] for r in rows),
        "no_truth_no_synth": [r["id"] for r in rows if not r["truth_on_disk"] and not r["truth_to_get"] and not r["soft"] and r["synth"] in ("no", "python:hard")],
    }


def to_markdown(max_aliases: int = 3) -> str:
    head = "| Family | Leaf | Also called | Exact truth on disk | Exact truth after download | Soft / attribute labels | Synthesizable |\n|---|---|---|---|---|---|---|"
    out = [head]
    for r in coverage():
        alias = ", ".join(a for a in r["aliases"][:max_aliases])
        out.append(f"| {r['family']} | {r['name']} | {alias} | {', '.join(SOURCES[k]['name'] for k in r['truth_on_disk']) or '-'} | "
                   f"{', '.join(SOURCES[k]['name'] for k in r['truth_to_get']) or '-'} | {', '.join(r['soft']) or '-'} | {r['synth']} |")
    return "\n".join(out)


def export(path: str) -> None:
    doc = {"version": "2026-10-25", "families": FAMILIES, "leaves": [asdict(l) for l in LEAVES], "sources": SOURCES,
           "maps": {"pipal_subtypes": PIPAL_SUBTYPES, "kadid10k": KADID_TO_LEAF, "tid2013": TID2013_TO_LEAF, "tid2013_names": TID2013_NAMES, "csiq": CSIQ_TO_LEAF, "live_r2": LIVE_TO_LEAF,
                    "live_md_chains": LIVE_MD_CHAINS, "mdid_recipe": MDID_RECIPE, "imagenet_c": IMAGENET_C_TO_LEAF, "dq495k": DQ495K_TO_LEAF,
                    "koniqpp": KONIQPP_CLASSES, "spaq": SPAQ_ATTRIBUTES, "seagull3k": SEAGULL3K_TO_LEAF, "vida_ugc": VIDA_UGC_TO_LEAF,
                    "qbench": QBENCH_TO_LEAF, "clive_vote": CLIVE_VOTE_TO_LEAF},
           "severity": {"scales_in_literature": SEVERITY_SCALES, "proposed": PROPOSED_SEVERITY}}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)


def self_test() -> dict:
    problems = []
    for name, m in [("kadid", KADID_TO_LEAF), ("tid2013", TID2013_TO_LEAF), ("csiq", CSIQ_TO_LEAF), ("live", LIVE_TO_LEAF), ("imagenet_c", IMAGENET_C_TO_LEAF), ("dq495k", DQ495K_TO_LEAF), ("qbench", QBENCH_TO_LEAF)]:
        for k, v in m.items():
            if v not in LEAF_BY_ID:
                problems.append(f"{name}:{k} -> unknown leaf {v}")
    for k, v in VIDA_UGC_TO_LEAF.items():
        if v is not None and v not in LEAF_BY_ID:
            problems.append(f"vida:{k} -> {v}")
    for k, (_nm, v) in PIPAL_SUBTYPES.items():
        if v not in LEAF_BY_ID:
            problems.append(f"pipal:{k} -> {v}")
    for d in (KONIQPP_CLASSES, SPAQ_ATTRIBUTES):
        for k, (_, ls, _) in d.items():
            problems += [f"{k} -> {x}" for x in ls if x not in LEAF_BY_ID]
    for d in (SEAGULL3K_TO_LEAF, CLIVE_VOTE_TO_LEAF, LIVE_MD_CHAINS, MDID_RECIPE):
        for k, ls in d.items():
            problems += [f"{k} -> {x}" for x in ls if x not in LEAF_BY_ID]
    # every leaf's own display name must resolve to itself
    for l in LEAVES:
        hit = canonical(l.name)
        if hit != ("leaf", l.id):
            problems.append(f"name '{l.name}' resolves to {hit}")
    # every TID2013 verbatim name must resolve to the mapped leaf (or at least its family)
    tid_exact = 0
    for i, nm in TID2013_NAMES.items():
        hit = canonical(nm)
        want = TID2013_TO_LEAF[i]
        if hit == ("leaf", want):
            tid_exact += 1
        elif not (hit and hit[0] == "family" and hit[1] == family_of(want)):
            problems.append(f"TID #{i} '{nm}' -> {hit}, want {want}")
    # KADID names from distortions.py must resolve to the mapped leaf
    try:
        from distortions import KADID  # type: ignore
    except Exception:  # pragma: no cover
        KADID = {}
    kadid_exact = 0
    for i, (nm, _cat) in KADID.items():
        hit = canonical(nm)
        if hit == ("leaf", KADID_TO_LEAF[i]):
            kadid_exact += 1
        else:
            problems.append(f"KADID #{i} '{nm}' -> {hit}, want {KADID_TO_LEAF[i]}")
    return {"problems": problems, "tid2013_names_exact": f"{tid_exact}/24", "kadid_names_exact": f"{kadid_exact}/{len(KADID)}", **summary()}


if __name__ == "__main__":
    import argparse, sys
    p = argparse.ArgumentParser(description="Unified distortion taxonomy: self-test, export, markdown table")
    p.add_argument("--export", help="write the taxonomy as JSON to this path")
    p.add_argument("--markdown", action="store_true", help="print the coverage table as Markdown")
    p.add_argument("--resolve", nargs="*", help="phrases to map to leaves / families")
    a = p.parse_args()
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    print(json.dumps(self_test(), indent=1))
    if a.export:
        export(a.export); print("exported", a.export)
    if a.markdown:
        print(to_markdown())
    for ph in a.resolve or []:
        print(repr(ph), "->", canonical(ph))
