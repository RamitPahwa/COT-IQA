# synth: graded, labelled synthetic distortions

Python port of the KADIS-700k distortion operators plus the extra leaves of `scripts/reasondata/taxonomy.py`, used to
build labelled training / benchmark images from the KADIS pristine set (`data/kadis/kadis700k/ref_imgs`,
140,000 PNGs, all 512x384). Pillow + NumPy + SciPy only (JPEG 2000 via Pillow's OpenJPEG, WebP/AVIF via Pillow's codecs).

| file | role |
| --- | --- |
| `distort.py` | `OPERATORS[leaf].apply(img, level, rng) -> (img, params)`, `apply_regional`, `apply_chain`, `SKIPPED`, `describe()` |
| `make_set.py` | CLI that writes `images/<leaf>/S000123.png` + `manifest.jsonl` (singles, regional, mixtures, pristine) |
| `saliency.py` | spectral-residual + local-contrast saliency map and `place_box` (salient / non-salient / random box placement) |
| `preview.py` | contact sheets (pristine + levels 1..5 per ref) and the PSNR / SSIM monotonicity check |

Every operator works in float32 RGB [0,1], clips, returns uint8 RGB of the input size, and takes all randomness from the
`numpy.random.Generator` it is given (structural choices such as angle, direction, pattern are drawn first, so one seed
gives the same choice at every level). Levels 1..5 map to `PROPOSED_SEVERITY[level]` = slight, moderate, strong, severe,
extreme. Directional and multi-variant operators (`saturation_change`, `mean_shift`, `contrast_change`, `pattern_noise_other`,
`smoothing_filter`, `uneven_illumination`, `geometric_warp`, `weather_particles`, `modern_codec`) draw a variant from the rng
unless it is forced with `op.apply(img, level, rng, **{op.mode_kw: variant})`; the variant is always recorded in `params`
(`direction`, `mode`, `pattern`, `filter`, `codec`). `make_set.py` alternates variants across the per-leaf images.

## Calibration

KADID's level tables (`kadis700k/imdist_generator.m`) were kept wherever the five levels are already a sensible ladder
("faithful"). They were changed ("recalibrated") where KADID's level 1 is literally the identity or invisible (Gaussian blur
sigma 0.1, motion length 1, jitter 0.05 px, saturation x1) or where KADID's middle level is the identity and the two halves
point in opposite directions (mean shift, contrast). New operators ("new") were tuned by eye on 512-px images so that level 1
is just visible when compared with the pristine image and level 5 is severe but the scene stays recognisable; the KADIS refs
are all 512x384, so that is the resolution the ladders were tuned at (the task's 1024-px target never arises with these refs).
The preview run (3 refs x 5 levels for every operator and variant) showed PSNR and a luma SSIM strictly decreasing from
level 1 to 5 for every ref after the fixes below.

### Operators

Level values are listed 1 -> 5. "K" = KADID operator, "faithful" / "recalibrated" / "new" as above.

**noise**

| leaf | what it does | levels | source |
| --- | --- | --- | --- |
| white_gaussian_noise | additive Gaussian per channel | variance 0.001, 0.002, 0.003, 0.005, 0.01 | K imnoisegauss, faithful |
| chroma_noise | Gaussian noise in Cb/Cr only (full-range YCbCr) | sigma 0.025, 0.045, 0.07, 0.10, 0.14 | K imnoisecolorcomp, recalibrated: KADID noises all three YCbCr planes at var 1e-4..3e-3, which as chroma-only noise is invisible |
| spatially_correlated_noise | white noise low-passed (sigma 1.5 px), re-normalised | sigma 0.03, 0.05, 0.075, 0.11, 0.16 | new (TID #3) |
| masked_noise | noise weighted by the smoothed luma gradient (hidden in flat areas) | sigma_max 0.07, 0.11, 0.16, 0.23, 0.32 | new (TID #4) |
| high_frequency_noise | white noise minus its sigma-1 blur, re-normalised | sigma 0.03, 0.05, 0.07, 0.10, 0.14 | new (TID #5) |
| impulse_noise | salt & pepper, independent per channel (coloured specks, as imnoise does on RGB) | density 0.001, 0.005, 0.01, 0.02, 0.03 | K imnoiseimpulse, faithful |
| multiplicative_speckle_noise | J = I + sqrt(12 v) I (U - 0.5) | v 0.001, 0.005, 0.01, 0.02, 0.05 | K imnoisemultiplicative, faithful |
| shot_poisson_noise | Poisson(I x photons) / photons | photons 500, 200, 80, 30, 12 | new (ImageNet-C shot noise, rescaled for 512 px) |
| pink_noise | 1/f amplitude field (f floor 1/48 px^-1), shared by the channels | sigma 0.03, 0.05, 0.08, 0.12, 0.17 | new (CSIQ fnoise) |
| uniform_noise | U(-a, a) per channel, a = sigma sqrt 3 | sigma 0.03, 0.05, 0.07, 0.10, 0.14 | new |
| sensor_grain | Lab L grain x (1 - L) (strongest in shadows), half fine + half sigma-0.8 grain, plus a/b chroma grain | luma sigma 0.035, 0.06, 0.09, 0.13, 0.18 | K imgrain idea (never used by KADIS), new ladder |
| pattern_noise_other | additive sine grating / checkerboard / two-grating moire | amplitude 0.02, 0.04, 0.07, 0.11, 0.16 | new |

**blur**

| leaf | what it does | levels | source |
| --- | --- | --- | --- |
| gaussian_blur | imgaussfilt | sigma 0.6, 1.0, 1.8, 3.0, 5.0 | K imblurgauss, recalibrated (KADID 0.1, 0.5, 1, 2, 5: sigma 0.1 is the identity) |
| defocus_blur | fspecial('disk') | radius 1, 2, 4, 6, 8 | K imblurlens, faithful |
| motion_blur | fspecial('motion'), random angle | length 3, 5, 8, 12, 16 | K imblurmotion, recalibrated (KADID 1, 2, 4, 6, 10: length 1 is the identity) |
| zoom_blur | mean of copies zoomed about the centre | max zoom 0.008, 0.015, 0.03, 0.055, 0.09 | new (ImageNet-C's 224-px table is far too strong) |
| glass_blur | blur, random integer pixel shuffles, blur | (sigma, delta, iters) (0.5,1,1) (0.8,2,1) (1,2,2) (1.3,3,2) (1.6,4,3) | new (ImageNet-C, softened) |
| jitter | imscatter: 5 rounds of per-pixel Gaussian displacement, bicubic | std 0.25, 0.4, 0.6, 0.85, 1.2 px | K imjitter, recalibrated (KADID 0.05, 0.1, 0.2, 0.5, 1: first two invisible) |
| smoothing_filter | median (PIL rank filter) or mean (box) | size 3, 5, 7, 9, 13 | new |
| downsampling_reconstruction | LANCZOS down, bicubic up | factor 1.5, 2, 3, 4, 6 | new |
| denoising_oversmoothing | Gaussian noise, 3x3 median, then edge-aware blend of a light blur at edges and a strong blur in flat areas | noise var 0.01, 0.03, 0.05, 0.1, 0.15; flat sigma 1.3 .. 4.5 | K imdenoise, recalibrated: KADID runs DnCNN, which is not available here |
| aliasing_jaggies (spatial) | point-sampled NEAREST down, bilinear up | factor 1.5, 2, 3, 4, 6 | new; bilinear (not nearest) upscale so it does not duplicate pixelation |

**compression**

| leaf | what it does | levels | source |
| --- | --- | --- | --- |
| jpeg | libjpeg 4:2:0 | quality 43, 36, 24, 7, 4 | K imcompressjpeg, faithful |
| jpeg2000 | OpenJPEG irreversible 9/7, rate control | compression ratio 16, 32, 45, 120, 400 | K imcompressjp2k, faithful (registered only if `PIL.features.check('jpg_2000')`) |
| modern_codec | AVIF (AV1 intra) or WebP (VP8 intra), chosen per image | AVIF q 60, 40, 25, 12, 3; WebP q 50, 25, 10, 3, 0 | new (needs the Pillow avif / webp codecs; WebP alone never drops below ~26 dB at 512 px) |
| color_quantization_dither | rgb2ind(I, n) with Floyd-Steinberg dither (median-cut palette) | colours 64, 48, 32, 16, 8 | K imcolorquantize, faithful |
| quantization_posterization | multithresh over pooled RGB (multi-Otsu via 1-D k-means), bands mapped to their upper threshold | thresholds 20, 16, 13, 10, 7 | K imnoisequantize, faithful |
| compression_of_noisy_image | Gaussian noise then JPEG | sigma 0.03 .. 0.14; quality 45, 35, 25, 15, 8 | new (TID #21) |

**transmission**

| leaf | what it does | levels | source |
| --- | --- | --- | --- |
| local_block_distortion | random 32x32 rectangles, flat random colour (KADID) or intensity-shifted copy | 2, 4, 6, 8, 10 blocks | K imcolorblock, faithful |
| non_eccentricity_patch | 16x16 patches copied within +-8 px | 20, 40, 60, 80, 100 patches | K imnoneccentricity, faithful |
| ghosting | blend with a shifted copy | alpha 0.12 .. 0.45, shift 3 .. 16 px | new |

**colour**

| leaf | what it does | levels | source |
| --- | --- | --- | --- |
| saturation_change | Lab a/b scaled; `direction` decrease / increase | decrease x 0.75, 0.55, 0.35, 0.15, 0; increase x 1.4, 1.8, 2.5, 3.5, 6 | K imsaturate / imcolorsaturate, recalibrated (KADID #8 level 1 is x1 = identity and 6, 9 are both fully clipped; KADID #7 is HSV S x 0.4 .. -0.4, level 1 already strong, level 5 inverts hue) |
| color_shift_cast | per-channel gains 1 + m v, random zero-mean tint direction | m 0.04, 0.08, 0.13, 0.19, 0.26 | new; KADID's imcolorshift (spatial shift of G at edges) is channel misregistration, not a cast |
| chromatic_aberration | R scaled by 1 + k, B by 1 - k about the centre | k 0.002, 0.004, 0.007, 0.011, 0.016 (0.6 .. 5 px at the corners) | new |
| color_diffusion | Lab a/b Gaussian blur, sigma = 1.5 amount + 2 | sigma 3.5, 6.5, 11, 14, 20; chroma gain 1, 1.2, 1.4, 1.7, 2 | K imcolordiffuse, recalibrated: KADID also multiplies a/b by amount (x12 at level 5), tamed so the bleeding stays the point |

**tone**

| leaf | what it does | levels | source |
| --- | --- | --- | --- |
| overexposure_brighten | curves(I, 0.5 + a/2) per channel blended 2:1 with the same on Lab L | a 0.1, 0.2, 0.4, 0.7, 1.1 | K imbrighten, faithful |
| underexposure_darken | curves(I, 0.5 - a/2) | a 0.05, 0.1, 0.2, 0.4, 0.8 | K imdarken, faithful |
| mean_shift | I + s, `direction` up / down | abs(s) 0.04, 0.08, 0.13, 0.19, 0.26 | K immeanshift, recalibrated (KADID 0.15, 0.08, 0, -0.08, -0.15: level 3 identity, mixed directions) |
| contrast_change | curves(I, [0.25 - a/4, 0.75 + a/4]), `direction` | increase a 0.08, 0.15, 0.25, 0.4, 0.6; decrease a -0.3, -0.45, -0.6, -0.75, -0.9 | K imcontrastc, recalibrated (KADID 0.3, 0.15, 0, -0.4, -0.6: level 3 identity, mixed directions) |
| oversharpening | imsharpen on Lab L, Gaussian radius 3 | amount 1, 2, 3, 6, 12 | K imsharpenHi, faithful |
| uneven_illumination | vignette (off-centre axis) and/or warm flare blob; `mode` | corner darkening 15 .. 80 %; flare amplitude 0.12 .. 0.6 | new |

**spatial / environment**

| leaf | what it does | levels | source |
| --- | --- | --- | --- |
| pixelation | nearest down to z = 0.95 - s^0.6, nearest up | s 0.01, 0.05, 0.1, 0.2, 0.5 (z 0.89 .. 0.29) | K impixelate, faithful |
| geometric_warp | elastic (smooth random field, sigma 24 px) or affine (rotation + shear), reflect fill; `mode` | elastic 1.5, 3, 5, 8, 12 px; affine 0.8, 1.5, 3, 5, 8 deg + shear 0.01 .. 0.08 | new |
| occlusion | one dark soft-edged irregular blob | 5, 9, 14, 21, 30 % of the frame | new |
| haze_fog | I t + A (1 - t), smooth depth field (farther towards the top), A ~ U(0.8, 0.95) | beta 0.2, 0.45, 0.85, 1.5, 2.5 (mean t ~0.88 .. 0.2) | new |
| weather_particles | rain streaks (motion-blurred sparse specks, screen blend) or snow flakes + veil; `mode` | rain density 0.0015 .. 0.016, streak 8 .. 24 px; snow density 0.0008 .. 0.008 | new |

### Fixes made after the preview

* zoom_blur, glass_blur: ImageNet-C's 224-px tables were far too strong at 512 px (level 1 read as "strong"); rescaled.
* haze_fog beta 0.4 -> 0.2 at level 1; contrast increase a 0.15 -> 0.08 at level 1; saturation increase 1.5 .. 9 -> 1.4 .. 6
  (6 and 9 were indistinguishable neon).
* modern_codec: WebP at quality 0 is still ~26 dB on these images, so AVIF was added as a second codec with a steeper ladder.
* color_quantization_dither: PIL ignores `dither=` unless a palette is passed, so the first version produced no dither; fixed.
* aliasing_jaggies: factors 2 and 2.5 tied in PSNR on one ref (the only numeric monotonicity violation seen); widened to 1.5, 2, 3, 4, 6.
* geometric_warp affine: 0.5 deg at level 1 was invisible without the reference; 0.8 .. 8 deg now.
* occlusion edge feathered more (sigma 6) so it reads as a finger / lens obstruction rather than a paper cut-out.

## Skipped leaves

comfort_noise, learned_codec, screen_content_codec, super_resolution_artifacts, restoration_artifacts, generative_* (need a
specific codec, network or generator); channel_bit_errors (needs a real bitstream decoder's error behaviour); stitching_projection,
rendering_artifacts, tone_mapping (need multi-view, rendered or HDR source material); gamut_mapping (no agreed pixel operator;
loosely covered by saturation_change / color_shift_cast); retouching_filter (stylistic, not a graded degradation); none
(written by `make_set --pristine`) and intentional_effect. See `distort.SKIPPED`.

## make_set.py

```
python scripts/reasondata/synth/make_set.py --refs-dir <ref_imgs> --out-dir <dir> --per-leaf 6 --levels 1-5 \
    --mixtures 120 --regional 120 --pristine 60 --max-side 1024 --seed 2026
```

Manifest row: `{id, image, ref, leaf, family, level, severity, params, region, chain, kind, size}`. `kind` is single,
regional (`region` = {x, y, w, h, feather, area_frac} px; the operator runs on the whole frame and is masked in with a
Gaussian-feathered box; `params.placement`, `params.box_saliency`, `params.image_saliency_mean` and, for paired sets,
`params.pair` say where the box went, see below), mixture (`leaf` = joined chain such as `gaussian_blur+jpeg`, `family` = mixture, `level` null,
`severity` = word of the strongest step, `chain` = [{leaf, level, params}]), or pristine (leaf none, level 0). Mixture
pipelines: blur>jpeg, blur>noise, noise>jpeg, contrast>jpeg2000>noise (MDID order), darken>noise, downsample>jpeg; regional
leaves: `--regional-leaves` (default: gaussian_blur, defocus_blur, motion_blur, white_gaussian_noise, sensor_grain,
impulse_noise, jpeg, jpeg2000, pixelation, overexposure_brighten, underexposure_darken, contrast_change, saturation_change,
oversharpening, color_quantization_dither) at `--regional-levels` (default 2-5: level 1 confined to a box is often
invisible), spread evenly over the (leaf, level) cells with directional variants alternating. Every job is seeded from
(seed, job index) so the output is identical whatever the worker count. Refs are drawn without replacement across the run
while the pool lasts, preferring refs with long side >= `--min-long-side` (moot for KADIS: every ref is 512x384, and
`--max-side 1024` never resizes them); `--exclude-refs-from a/manifest.jsonl,b/manifest.jsonl` keeps the refs of earlier
sets out of the pool.

### Saliency-aware placement (`--regional-placement`, `saliency.py`)

The regional box can be put where a bottom-up saliency map is highest (`salient`), lowest (`nonsalient`), anywhere
(`random`, the default and the old behaviour) or alternately (`both`: consecutive jobs form a salient / non-salient pair
sharing leaf, level and variant, `params.pair` = pair number, so the two halves of a set can be compared directly). The
map (`saliency.saliency_map(img) -> float32 HxW in [0,1]`) is 50 % spectral residual (Hou and Zhang 2007: luminance
downscaled to 64 px wide, log-amplitude spectrum minus its 3x3 box-filtered version, inverse FFT, squared, Gaussian
sigma 3, bilinear upsample) and 50 % local contrast (standard deviation of luminance in a 16 px window), each
normalised so its 99.5th percentile is 1, then re-normalised; it takes ~20 ms per 512x384 image and needs nothing
beyond NumPy, SciPy and Pillow. `saliency.place_box(sal, area_frac, mode, rng) -> (x, y, w, h)` draws the box size
(aspect w/h log-uniform in [0.6, 1.7], area fraction uniform in `area_frac`, default (0.15, 0.45)) and evaluates the
mean saliency of every position on a 16 px grid (plus the far edge) with an integral image; ties are broken randomly.
`distort.apply_regional(..., box=, placement=, saliency=)` applies a precomputed box and records `params.placement`
(`salient` | `nonsalient` | `random` | `given`), `params.box_saliency` (mean saliency inside the box) and
`params.image_saliency_mean`; without `box` it draws the random box exactly as before (bit-identical to synth_v1).
`--preview-sheet <png>` writes a contact sheet of regional images with the box drawn and the saliency map inset.

`data/synth_where_v1` was built this way (`--per-leaf 0 --mixtures 0 --pristine 0 --regional 3000
--regional-placement both --max-side 1024 --seed 2027 --exclude-refs-from synth_v1/manifest.jsonl`): 3,000 regional images
on 3,000 fresh refs, 1,500 salient / 1,500 non-salient, 15 leaves x levels 2-5 x 2 placements = 50 per cell, 0.94 GB in
17 s. Mean box saliency 0.370 (sd 0.10) for salient vs 0.178 (sd 0.09) for non-salient boxes (image mean 0.26; Cohen's d
2.0); 1 of 1,500 salient boxes is below its own image mean, 33 of 1,500 non-salient boxes are above it (images with no flat
region). Known biases of a bottom-up map: "salient" prefers high-contrast texture (foliage, tiles) over a smooth subject,
and "nonsalient" can land on a smooth subject (a sliced onion, a cake) in front of a busy background; a centre prior
would reduce both if that matters for a given experiment.

## preview.py

```
python scripts/reasondata/synth/preview.py --refs-dir <ref_imgs> --out-dir <dir> --n-refs 3 --seed 0
```

One contact sheet per leaf and variant (`<leaf>[@variant].png`, rows = refs, columns = pristine + levels 1..5, ~2400 px wide,
PSNR / SSIM under each tile), the individual images under `images/`, `metrics.json`, and a list of (leaf, ref) pairs whose
PSNR or SSIM does not decrease monotonically with level.
