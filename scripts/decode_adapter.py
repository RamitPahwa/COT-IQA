"""Eval-only greedy decode of a saved adapter (epoch dir), resumable.

Finishes the --eval pass of train_arm.py for a run whose training completed but whose decode was
interrupted, or decodes extra manifests (external sets): loads adapter/ and heads.pt, restores the
visible register and scales, rebuilds an input-side register (TeacherRegister / SaliencyRegister)
from the saved state, and appends to <out-dir>/<manifest stem>.<mode>.jsonl, skipping ids already
written. Input-side registers need the teacher's eval features: pass STEM=PATHS specs with
--teacher-eval-input / --saliency-eval-input (the specs saved in heads.pt are used as well).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "grpo"))

from train_arm import (CompositeRegister, QFormerRegister, SaliencyRegister, TeacherRegister, TypedFuse, TypedQueries,  # noqa: E402
                       TypedSaliencyRegister, VisionQFormerRegister, decode_manifest, load_zoom_boxes, scorer_depth)


def load_caches_path(path):
    """id -> (tokens, scale ids, hse) of one qwenvit cache file (for the GRPO distortion queries)."""
    import numpy as np
    import torch
    from train_arm import load_token_data
    d = load_token_data(path, None, "none", 0)
    return {i: (d["tokens"][r], d["scale"][r], torch.from_numpy(np.asarray(d["hse"][r]).astype(np.int64))) for i, r in d["index"].items()}


def rebuild_input_register(heads, args):
    """TeacherRegister or SaliencyRegister from heads.pt, or (None, []) for ordinary adapters."""
    import numpy as np
    import torch

    flags = heads.get("flags", {})
    state = {k[len("teacher."):]: v for k, v in heads["aux"].items() if k.startswith("teacher.")}
    if not state:
        return None, []
    n_reg, hidden = state[next(k for k in ("base", "qf.base", "sal.base") if k in state)].shape
    qf_kwargs = dict(blur=bool(flags.get("qformer_blur")), attrs=bool(flags.get("attr_queries")),
                     free=int(flags.get("free_queries") or 0), token_per_query=bool(flags.get("token_per_query")),
                     legible=bool(flags.get("legible_registers")), loc=bool(flags.get("attr_loc")))
    if flags.get("qformer_vision"):  # Q-Former over the VLM's own visual tokens: no eval cache
        width = state["queries"].shape[-1]
        if "in_proj.1.weight" in state:
            kind, vis_dim = "proj", state["in_proj.1.weight"].shape[1]
        else:  # direct: separate k_proj_weight (dim x kv) when kv != dim, packed in_proj_weight when kv == dim
            kind = "direct"
            vis_dim = state["blocks.0.cross.k_proj_weight"].shape[1] if "blocks.0.cross.k_proj_weight" in state else width
        import train_arm

        train_arm.ZOOM_REGISTERS = bool(flags.get("zoom_registers"))  # the crop is a register view of its own
        n_scales = len(flags.get("scales", [1])) + (int(flags.get("zoom_crops") or 1) if flags.get("zoom_registers") else 0)
        select = int(flags.get("qformer_vision_select") or 0)
        reg = VisionQFormerRegister(hidden, torch.zeros(1, hidden), vis_dim, n_scales, width=width,
                                    layers=flags["qformer_layers"], heads=flags["qformer_heads"], input=kind, select=select,
                                    mlp_width=state["sel_mlps.0.0.weight"].shape[0] if select else 512,
                                    grade_bins=state["grade_head.weight"].shape[0] if "grade_head.weight" in state else 0,  # --grade-register token; its words load with the state
                                    patches=bool(flags.get("qformer_vision_patches")), **qf_kwargs)
        reg.grade_gate = float(getattr(args, "grade_gate", 0) or 0)  # --grade-gate: decode-time confidence gate
        specs = []
    elif flags.get("saliency_input") and flags.get("qformer"):
        # QFormerRegister (keys at the root) or CompositeRegister (qf.* + sal.*), see train_arm.build_qformer_register
        qstate = {k[3:]: v for k, v in state.items() if k.startswith("qf.")} or state
        dim = qstate["ln_out.weight"].shape[0]
        layers = len({k.split(".")[1] for k in qstate if k.startswith("blocks.")})
        scale_map = [int(s) for s in flags["saliency_scale_map"].split(",")]
        if "qformer_blur" not in flags:  # checkpoints from before the flag: a second query per scale is the blur query
            qf_kwargs["blur"] = qstate["queries"].shape[1] > 1
        reg = QFormerRegister(hidden, torch.zeros(1, hidden), dim, scale_map, layers=layers,
                              heads=flags.get("qformer_heads", 6), **qf_kwargs)
        if any(k.startswith("sal.") for k in state):
            sstate = {k[4:]: v for k, v in state.items() if k.startswith("sal.")}
            select = int(flags.get("qformer_plus_select") or 0)  # top-K tokens of every scale, or one plus-saliency scale
            sal = SaliencyRegister(hidden, torch.zeros(1, hidden), dim, scale_map if select else [int(flags["plus_saliency_scale"])],
                                   shared=not any(k.startswith("scorers.1.") for k in sstate),
                                   width=sstate["scorers.0.0.weight"].shape[0], mlp_width=sstate["mlps.0.0.weight"].shape[0],
                                   tau=flags.get("saliency_tau", 1.0),
                                   score=any(k.startswith("score_heads.") for k in sstate), depth=scorer_depth(sstate),
                                   select=select)
            reg = CompositeRegister(reg, sal)
        specs = list(args.saliency_eval_input) + list(flags.get("saliency_eval_input") or [])
    elif flags.get("saliency_input"):
        typed = bool(flags.get("typed_queries"))
        sstate = {k[4:]: v for k, v in state.items() if k.startswith("sal.")} if typed else state
        dim, mlp_width = sstate["mlps.0.0.weight"].shape[1], sstate["mlps.0.0.weight"].shape[0]
        width = sstate["scorers.0.0.weight"].shape[0]
        shared = not any(k.startswith("scorers.1.") for k in sstate)
        scale_map = [int(s) for s in flags["saliency_scale_map"].split(",")]
        import train_arm

        train_arm.SCOPE_EVERY_REGISTER = bool(flags.get("saliency_select"))
        train_arm.ZOOM_REGISTERS = bool(flags.get("zoom_registers"))
        reg = SaliencyRegister(hidden, torch.zeros(1, hidden), dim, scale_map, shared=shared,
                               cls=bool(flags.get("saliency_cls")), width=width, mlp_width=mlp_width,
                               tau=flags.get("saliency_tau", 1.0), select=int(flags.get("saliency_select") or 0),
                               score=any(k.startswith("score_heads.") for k in sstate), depth=scorer_depth(sstate),
                               grid=train_arm.parse_grid(flags.get("saliency_grid"), len(scale_map)),
                               fuse_rest=bool(flags.get("saliency_fuse_rest")))
        train_arm.REGISTER_VIEWS = train_arm.grid_views(reg.grid) if reg.grid else None
        train_arm.GLOBAL_TAIL = 0
        if typed:  # TypedSaliencyRegister: saliency part under sal.*, typed queries under typed.*
            tstate = {k[6:]: v for k, v in state.items() if k.startswith("typed.")}
            tq = TypedQueries(hidden, torch.zeros(1, hidden), dim, n_typed=len(flags["typed_families"]),
                              typed_scale=flags.get("typed_scale", 2),
                              layers=len({k.split(".")[1] for k in tstate if k.startswith("blocks.")}),
                              heads=flags.get("typed_heads", 6), score=bool(flags.get("typed_score")))
            reg = TypedSaliencyRegister(reg, tq, TypedFuse(hidden, dim, stable=bool(flags.get("typed_fuse_stable"))) if flags.get("typed_fuse") else None)
            train_arm.GLOBAL_TAIL = tq.n_typed
        specs = list(args.saliency_eval_input) + list(flags.get("saliency_eval_input") or [])
    else:
        dims = [state[f"mlps.{k}.0.weight"].shape[1] for k in range(n_reg)]
        width = state["mlps.0.0.weight"].shape[0]
        stats = [(np.zeros(d, np.float32), np.ones(d, np.float32)) for d in dims]
        reg = TeacherRegister(dims, hidden, stats, torch.zeros(n_reg, hidden), width=width)
        specs = list(args.teacher_eval_input) + list(flags.get("teacher_eval_input") or [])
    # --aes-targets trains an aesthetic head that no decode, readout or GRPO rollout uses; the register is built without it
    reg.load_state_dict({k: v for k, v in state.items() if "aes_heads." not in k})
    return reg.cuda().eval(), specs


def grade_probs(reg):
    """Bin probabilities of the grade head from the register's last forward (--grade-register), or None."""
    import torch

    logits = getattr(reg, "last_grade_logits", None)
    if logits is None:
        return None
    return [round(float(p), 4) for p in torch.softmax(logits.detach().float(), -1)]


def attach_records(path, extra):
    """Add extra[id] fields to the records of a decode jsonl in place; returns how many records gained fields."""
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    n = 0
    for row in rows:
        if row["id"] in extra:
            row.update(extra[row["id"]])
            n += 1
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return n


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor

    from cotiqa.attention import load_full_base, load_qwen
    from cotiqa.vlm import BlockCapture, view_features, vision_tokens

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="base checkpoint; default: the one the adapter trained on (flags), else Qwen2.5-VL-7B")
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "flash_attention_3"],
                        help="attention backend (cotiqa.attention); flash_attention_3 needs a Hopper GPU")
    parser.add_argument("--adapter", required=True, help="epoch dir with adapter/ and heads.pt")
    parser.add_argument("--eval", action="append", default=[], help="MANIFEST:MODE, repeatable")
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out-dir", default=None, help="default: the adapter's run dir")
    parser.add_argument("--batch", type=int, default=1, help="rows decoded together (generate_greedy_batch); 1 = one at a time")
    parser.add_argument("--shard", default="0/1",
                        help="I/N: decode rows I, I+N, ... into <stem>.<mode>.shardIofN.jsonl (scripts/merge_shards.py joins them)")
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--upscale-to", type=int, default=0, help="enlarge eval images with fewer pixels to this many (LANCZOS, aspect kept) before the views are built; 786432 = KonIQ's 1024x768; 0 = off")
    parser.add_argument("--scales", default=None,
                        help="comma list overriding the adapter's scales, e.g. U786432,L384,L224 to upsample the full view")
    parser.add_argument("--no-register", action="store_true",
                        help="ablation: decode with no register tokens (input or visible), the prompt's image views unchanged")
    parser.add_argument("--grade-gate", type=float, default=0.0,
                        help="--grade-register checkpoints: show the grade token's evidence only when the grade head's top bin probability reaches this value (0 = always)")
    parser.add_argument("--drop-qformer-queries", action="store_true",
                        help="ablation (vision Q-Former with --qformer-vision-select): drop the Q-Former query registers, keep the top-K selected token registers")
    parser.add_argument("--teacher-eval-input", action="append", default=[],
                        help="STEM=NPZ[,NPZ...] teacher features per manifest stem (oracle registers)")
    parser.add_argument("--saliency-eval-input", action="append", default=[],
                        help="STEM=TOKENS_NPZ[,CLS_NPZ] per manifest stem (saliency registers)")
    parser.add_argument("--teacher-control", default=None, help="none | shuffle; default: as trained")
    parser.add_argument("--seed", type=int, default=17, help="seed of the shuffle control permutation")
    parser.add_argument("--query-tokens", action="append", default=[],
                        help="STEM=QWENVIT_B7_NPZ: GRPO checkpoints with queries.pt add the distortion queries' register delta")
    args = parser.parse_args()

    heads = torch.load(f"{args.adapter}/heads.pt", map_location="cuda", weights_only=False)
    flags = heads.get("flags", {})
    args.model = args.model or flags.get("model") or "checkpoints/qwen2.5-vl-7b-instruct"
    max_pixels = args.max_pixels or flags.get("max_pixels", 200704)
    if args.max_pixels is None and "max_pixels" not in flags:
        print(f"WARNING: adapter has no max_pixels flag; decoding at {max_pixels} px (pass --max-pixels if it trained elsewhere)", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=3136, max_pixels=max_pixels)
    model = load_qwen(args.model, args.attn).cuda().eval()
    load_full_base(model, args.adapter, flags)
    adapter_dir = f"{args.adapter}/adapter/policy" if Path(f"{args.adapter}/adapter/policy").is_dir() else f"{args.adapter}/adapter"
    model = PeftModel.from_pretrained(model, adapter_dir).eval()  # GRPO checkpoints keep the policy adapter in adapter/policy
    base = model.get_base_model()
    from cotiqa.reader import CrossAttentionReader

    reader = CrossAttentionReader.from_heads(base, heads)  # --xattn-layers checkpoints: the LM reads the block tokens itself
    if reader is not None:
        reader.cuda().eval()
        print({"xattn": reader.config()}, flush=True)
    scales = args.scales.split(",") if args.scales else flags.get("scales", [1])
    if args.scales and len(scales) != len(flags.get("scales", [1])):
        raise ValueError("--scales must keep the adapter's number of views (registers are scoped per view)")
    if args.upscale_to:
        import train_arm

        train_arm.UPSCALE_TO = args.upscale_to
    if flags.get("zoom_boxes"):  # single-call zoom: the same crop file the adapter trained with covers the eval ids
        print({"zoom_boxes": flags["zoom_boxes"], "n": load_zoom_boxes(flags["zoom_boxes"], flags.get("zoom_crops", 1), flags.get("zoom_subject"), flags.get("zoom_atypical", False))}, flush=True)
    input_reg, specs = (None, None) if args.no_register else rebuild_input_register(heads, args)
    control = args.teacher_control or flags.get("teacher_control", "none")
    if input_reg is not None:
        register = None
    else:
        register = heads["extra"]["register"].cuda() if flags.get("reg_visible") and not args.no_register else None
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.adapter).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    print({"adapter": args.adapter, "scales": scales, "max_pixels": max_pixels,
           "register": None if register is None else tuple(register.shape),
           "input_register": None if input_reg is None else {"kind": type(input_reg).__name__,
                                                             "registers": int(input_reg.base.shape[0]),
                                                             "control": control, "specs": specs}}, flush=True)
    for spec in args.eval:
        manifest, mode = spec.rsplit(":", 1)
        stem = Path(manifest).stem
        shard = tuple(int(x) for x in args.shard.split("/"))
        out_path = out_dir / (f"{stem}.{mode}.jsonl" if shard[1] == 1 else f"{stem}.{mode}.shard{shard[0]}of{shard[1]}.jsonl")
        kept = register
        grade_log = {}  # --grade-register checkpoints: per-image grade probabilities, attached to the records after the decode
        if isinstance(input_reg, VisionQFormerRegister):
            capture = (BlockCapture(base, flags["qformer_vision_block"], patches=bool(flags.get("qformer_vision_patches")))
                       if flags.get("qformer_vision_block") is not None else None)
            def kept(image_id, image_embeds, inputs, image=None):  # the register reads the eval image's visual tokens
                if flags.get("replace_visual"):
                    input_reg.set_tokens(*vision_tokens(base, processor, image, scales, "cuda", capture=capture))
                else:
                    input_reg.set_tokens(*view_features(image_embeds, inputs, capture))
                reg = input_reg(image_id).detach()
                probs = grade_probs(input_reg)
                if probs is not None:
                    grade_log[image_id] = {"grade_p": probs}
                return reg[len(input_reg.qf_assign):] if args.drop_qformer_queries else reg
        elif input_reg is not None:
            if not input_reg.load_eval(stem, specs, control, args.seed):
                print(json.dumps({"skip_eval": spec, "reason": f"no eval-input spec for manifest stem {stem}"}), flush=True)
                continue
            kept = lambda image_id, image_embeds=None, inputs=None, image=None: input_reg(image_id).detach()  # noqa: E731
            qpath = Path(args.adapter) / "queries.pt"
            if qpath.exists():
                from cotiqa.distortion_queries import DistortionQueries
                from pretrain_queries import batchify, load_caches  # noqa: E402
                qs = torch.load(qpath, map_location="cuda", weights_only=False); c = qs["config"]
                qm = DistortionQueries(c["in_dim"], c["n_families"], c["n_leaves"], c["n_queries"], c["d"], c["layers"],
                                       lm_hidden=input_reg.base.shape[1], n_registers=input_reg.base.shape[0]).cuda().eval()
                qm.load_state_dict(qs["state"])
                spec = dict(x.split("=", 1) for x in args.query_tokens)[stem]
                qc = load_caches_path(spec)
                def kept(image_id, image_embeds=None, inputs=None, image=None, qm=qm, qc=qc):  # noqa: E306
                    qm(*batchify([qc[image_id]], "cuda"))
                    return (input_reg(image_id) + qm.register_delta()[0].to(input_reg.base.dtype)).detach()
        reg_assign = getattr(input_reg, "assign", None)
        if args.drop_qformer_queries:  # selected row r -> view r % V, as in VisionQFormerRegister.assign_rows
            if not (isinstance(input_reg, VisionQFormerRegister) and input_reg.select):
                raise ValueError("--drop-qformer-queries needs a vision Q-Former register with --qformer-vision-select")
            reg_assign = lambda n, v=len(input_reg.scale_map): [r % v for r in range(n)]  # noqa: E731
        with torch.inference_mode():
            decode_manifest(base, processor, manifest, mode, 0, out_path, args.data_root,
                            args.eval_limit, register=kept, scales=scales, shard=shard, batch=args.batch,
                            reg_assign=reg_assign, text_only=bool(flags.get("replace_visual")))
        print({"done": str(out_path)}, flush=True)
        if grade_log:
            print({"grade_p_attached": attach_records(out_path, grade_log), "grade_gate": args.grade_gate}, flush=True)


if __name__ == "__main__":
    main()
