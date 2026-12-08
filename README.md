# COT-IQA: Quality Registers Teach Multimodal LLMs to Reason About Image Distortions

Code for the CVPR 2027 submission. The model is Qwen3-VL-8B with a small register module that reads the vision
encoder's patch features. It writes a short quality rationale and then a score from 1 to 5:

```
<think>Image Quality Summary: ... Directions for Improvement: ... Issues to Avoid: ...</think>
<answer>2.73</answer>
```

Training has two stages, both on the KonIQ-10k training split only:

1. **Supervised fine-tuning** on rationales that end in the human MOS, with a digit loss on the score, score and
   grade heads, same-scene ranking losses and distortion queries on the register module.
2. **GRPO** with three rewards: score accuracy, ranking within the batch, and the order of an image and a
   synthetically degraded copy of it.

## Results

SRCC, mean of two seeds, greedy decoding, zero-shot on every set except KonIQ-10k.

| KonIQ-10k | KADID-10k | PIPAL | CLIVE | LIVE | CSIQ | AGIQA-3K | SPAQ | Mean (7) | ESPL-LIVE HDR | HRIQ 4K |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.953 | 0.787 | 0.549 | 0.886 | 0.857 | 0.840 | 0.742 | 0.914 | 0.802 | 0.794 | 0.867 |

PIPAL is scored on all 24,200 labelled images. Mean (7) covers KonIQ-10k to AGIQA-3K.

## Layout

| Path | Content |
|---|---|
| `src/cotiqa/` | prompts, views and decoding (`vlm.py`), attention backends, data loading, metrics and paired bootstrap (`evaluation.py`), degradation vocabulary (`damage.py`) |
| `scripts/train_arm.py` | supervised fine-tuning: register module, losses, multi-GPU full fine-tuning |
| `scripts/grpo/train_grpo2.py` | GRPO; `prompt_weights.py` computes the prompt sampling weights |
| `scripts/decode_adapter.py` | decodes a checkpoint on a manifest; `merge_shards.py` and `score.py` join and score the output |
| `scripts/degrade_images.py` | degraded copies for the pair reward (17 KADIS-style kinds, heavy copies, four HDR kinds) |
| `scripts/reasondata/` | rationale pipeline (tasks, generation, verification, rendering) and the synthetic distortion operators in `synth/` |
| `scripts/prepare_*.py`, `resize_spaq.py` | manifests for KonIQ-10k, KADID-10k and the evaluation sets |
| `scripts/launch.sh` | runs one command on N GPUs of a node, one process per GPU |
| `recipes/` | the commands of the paper, in order |
| `tests/` | unit tests (CPU only) |

## Setup

Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen            # torch 2.9.1+cu128, transformers 4.57.1, flash-attn-3 3.0.1, peft 0.17.1
uv run python -m unittest discover -s tests
```

FlashAttention-3 needs a Hopper-class GPU. On other GPUs set `ATTN=sdpa` for the recipes. Training fine-tunes all
weights of an 8B model and was run on four 141 GB GPUs; decoding fits on one smaller GPU.

Download `Qwen/Qwen3-VL-8B-Instruct` to `checkpoints/qwen3-vl-8b-instruct`.

## Pretrained checkpoint

One trained checkpoint (seed 23) is on Hugging Face: https://huggingface.co/ramitpahwa13/COT-IQA

```bash
hf download ramitpahwa13/COT-IQA --include "seed23/*" --local-dir checkpoints/cotiqa
CKPT=checkpoints/cotiqa/seed23 bash recipes/3_eval.sh
```

Pass `--adapter checkpoints/cotiqa/seed23` to `scripts/decode_adapter.py` to use it in the single-image example below.

## Data

No image or label is redistributed here. Download each set from its authors and place it under `data/`:

| Set | Location | Manifest |
|---|---|---|
| KonIQ-10k (1024x768, official split) | `data/koniq/1024x768/`, `data/koniq/koniq10k_scores_and_distributions.csv` | `prepare_manifests.py koniq` writes `koniq_train/val/test.jsonl` |
| KonIQ-10k training conversations (GR-IQA release) | json file of the release | `prepare_manifests.py gr` writes `train_gr.jsonl` |
| KADID-10k | `data/kadid10k/images/` | `prepare_manifests.py kadid` writes `kadid_test.jsonl` |
| CSIQ, LIVE, CLIVE, AGIQA-3K, SPAQ, PIPAL | `data/eval/<set>/` | `prepare_eval_manifests.py`; `resize_spaq.py` for the 512-pixel SPAQ protocol |
| KADIS-700k reference images | any directory | used by `reasondata/synth/make_set.py` for the synthetic attribute images |

A manifest is a jsonl file with one row per image: `id`, `dataset`, `split`, `content_id`, `image` (path relative
to `data/`), and `score` on the 1 to 5 scale for training rows or `label` on the native scale for evaluation rows.

The training manifest `train_curated_koniq.jsonl` adds a rationale to every row of `train_gr.jsonl`:

```bash
python scripts/reasondata/build_tasks.py --help          # facts and prompt per image
python scripts/reasondata/generate_rationales.py --help  # teacher model writes the rationale (API or local vLLM server)
python scripts/reasondata/verify_rationale.py --help     # consistency checks against the known rating
python scripts/reasondata/make_train_manifest.py --base data/manifests/train_gr.jsonl --out data/manifests/train_curated_koniq.jsonl
```

## Reproducing the paper

```bash
bash recipes/1_sft.sh            # stage 1, writes runs/sft/s17/epoch1 and scores it
bash recipes/2_grpo.sh           # stage 2, writes runs/grpo/s17/step1500 and scores it
bash recipes/3_eval.sh           # decode and score any checkpoint
bash recipes/4_hdr_extension.sh  # supplementary: 200 GRPO steps with HDR tone-mapping kinds
```

`SEED=23`, `NGPU=8` and the other variables at the top of `recipes/common.sh` can be set from the environment.
The paper's runs used four GPUs; GRPO draws `NGPU x PROMPTS` prompts per step, so keep the product at 32.
The reported checkpoints are the end of SFT epoch 2 and GRPO step 1,500, fixed before the runs.

Score one decode file, or compare two models on the same set with a paired bootstrap:

```bash
python scripts/score.py runs/grpo/s17/eval/step1500/kadid_test.reasoning.jsonl
python scripts/score.py runs/grpo/s17/eval/step1500/kadid_test.reasoning.jsonl --reference runs/sft/s17/eval/kadid_test.reasoning.jsonl
```

## Single image

`scripts/decode_adapter.py` takes any manifest, so a one-row manifest scores one image:

```bash
mkdir -p data/demo && cp my_photo.jpg data/demo/
echo '{"id": "demo", "dataset": "demo", "split": "test", "content_id": "demo", "image": "demo/my_photo.jpg", "label": 0}' > data/manifests/demo.jsonl
uv run python scripts/decode_adapter.py --attn sdpa --adapter runs/grpo/s17/step1500 --eval data/manifests/demo.jsonl:reasoning --out-dir runs/demo
cat runs/demo/demo.reasoning.jsonl
```

The decode-time prompt suffix of the HDR control experiment is read from the environment variable
`COTIQA_PROMPT_SUFFIX`; leave it unset otherwise.

## License

MIT, see [LICENSE](LICENSE). The base model and the datasets keep their own licences.
