"""Generate grounded rationale records from tasks (build_tasks.py) with Claude, directly or through the Message Batches API.

Passes:  explain  - the generator sees the image and the facts, returns the structured rationale (schema below);
         blind    - the generator sees only the image, returns {score, distortion_type_name}: its unaided judgement,
                    stored as verification.blind_score_1_5 / blind_distortion for the consistency check.
Backends: anthropic (default, Claude through the API) or local (--backend local: a vLLM OpenAI-compatible server
          running an open VLM, see scripts/reasondata/serve_vllm.sh; direct mode only, guided JSON decoding).
Modes:   direct        - concurrent calls now (pilots):           --mode direct --workers 8
         batch-submit  - submit Message Batches (50% price):      --mode batch-submit   (writes <out>.batches.json)
         batch-collect - fetch finished batches into records:     --mode batch-collect
         dry-run       - render the first prompt, estimate tokens and cost, call nothing.
Output records follow dataset/schema/rationale_record.schema.json; the run is resumable (ids already in --out are skipped).

python -I scripts/reasondata/generate_rationales.py --tasks dataset/tasks/kadid.jsonl --out dataset/records/kadid.explain.jsonl --mode dry-run
"""
from __future__ import annotations
import argparse, base64, io, json, sys, time, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PRICE = {"local": (0.0, 0.0), "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50), "claude-fable-5-1": (10.0, 50.0)}
MAX_SIDE = 1568  # above this the API downsamples anyway; we do it ourselves, losslessly where the set is synthetic

ASPECTS = ["sharpness", "noise", "compression", "color", "exposure", "contrast", "geometry", "generative_artifacts", "composition", "other"]
SEVERITY = ["none", "slight", "moderate", "strong", "severe", "extreme"]
CATEGORIES = ["blur", "noise", "compression", "transmission", "color", "tone", "spatial", "environment", "processing", "generative", "none",
              "exposure", "contrast", "geometry"]  # v3 families + the v2 words, so old task files still decode
EXPLAIN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["global_impression", "observations", "distortion_identified", "directions_for_improvement", "issues_to_avoid", "score"],
    "properties": {
        "global_impression": {"type": "string"},
        "observations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["aspect", "severity", "location", "evidence"],
            "properties": {"aspect": {"type": "string", "enum": ASPECTS}, "severity": {"type": "string", "enum": SEVERITY},
                           "location": {"type": "object", "additionalProperties": False, "required": ["kind", "description"],
                                        "properties": {"kind": {"type": "string", "enum": ["global", "region", "object"]}, "description": {"type": "string"},
                                                       "grid_cells": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}}}},
                           "evidence": {"type": "string"}}}},
        "distortion_identified": {"type": "object", "additionalProperties": False, "required": ["type_name", "category", "confidence"],
                                  "properties": {"type_name": {"type": "string", "description": "dominant degradation, or 'none'"},
                                                 "category": {"type": "string", "enum": CATEGORIES},
                                                 "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}},
        "directions_for_improvement": {"type": "array", "items": {"type": "string"}},
        "issues_to_avoid": {"type": "array", "items": {"type": "string"}},
        "score": {"type": "number"},
    },
}
BLIND_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["score", "distortion_type_name", "one_line_reason"],
                "properties": {"score": {"type": "number"}, "distortion_type_name": {"type": "string", "description": "dominant degradation, or 'none'"},
                               "one_line_reason": {"type": "string"}}}
BLIND_PROMPT = ("Rate the visual quality of this photograph on a 1 (bad) to 5 (excellent) scale as an expert image-quality assessor would, "
                "name the single dominant degradation you can see (or 'none'), and give one sentence of reason. Return JSON only.")
BLIND_V2 = False  # --blind-vocab: closed vocabulary appended to the blind prompt (prompt_id blind_v2)


def vocabulary_names():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from taxonomy import LEAVES  # noqa: E402
    return [l.name for l in LEAVES if l.id not in ("intentional_effect",)]


def blind_prompt():
    if not BLIND_V2: return BLIND_PROMPT
    return BLIND_PROMPT + " For the degradation name use one of these terms when one fits, otherwise your own short name: " + ", ".join(vocabulary_names()) + "."
SYSTEM = "You write careful, grounded image-quality rationales. Describe only what is visible. Return exactly the JSON requested."


def image_block(path: Path, lossless: bool):
    """Base64 image block. JPEG files small enough go through untouched; PNG/BMP are sent as PNG; large images are downscaled."""
    raw = path.read_bytes(); img = Image.open(io.BytesIO(raw)); w, h = img.size
    fmt = (img.format or "").upper()
    if fmt == "JPEG" and max(w, h) <= MAX_SIDE:
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(raw).decode()}}, (w, h), len(raw)
    img = img.convert("RGB")
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h); img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    buf = io.BytesIO()
    if lossless or fmt in ("PNG", "BMP"):
        img.save(buf, "PNG", optimize=True); mt = "image/png"
    else:
        img.save(buf, "JPEG", quality=95); mt = "image/jpeg"
    data = buf.getvalue()
    return {"type": "image", "source": {"type": "base64", "media_type": mt, "data": base64.standard_b64encode(data).decode()}}, img.size, len(data)


def build_params(task, pass_, model, effort, data_root, max_tokens):
    lossless = bool((task.get("ground_truth") or {}).get("distortion"))  # synthetic sets: never re-encode lossily
    block, size, nbytes = image_block(Path(data_root) / task["image"], lossless)
    text = task["prompt"] if pass_ == "explain" else blind_prompt()
    schema = EXPLAIN_SCHEMA if pass_ == "explain" else BLIND_SCHEMA
    params = {"model": model, "max_tokens": max_tokens, "system": SYSTEM,
              "messages": [{"role": "user", "content": [block, {"type": "text", "text": text}]}],
              "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}}}
    return params, size, nbytes


def custom_id(task_id: str, pass_: str) -> str:
    return pass_[:1] + "-" + hashlib.sha1(task_id.encode()).hexdigest()[:24]


def parse_message(msg):
    """(parsed_json or None, failure reason or None) from a Message object."""
    if msg.stop_reason == "refusal":
        return None, "refusal:" + str(getattr(getattr(msg, "stop_details", None), "category", None))
    if msg.stop_reason == "max_tokens":
        return None, "max_tokens"
    text = next((b.text for b in msg.content if b.type == "text"), None)
    if text is None: return None, "no_text"
    try:
        return json.loads(text), None
    except Exception as e:
        return None, f"bad_json:{e}"


def make_record(task, pass_, parsed, fail, model, served_model, usage):
    base = {"id": task["id"], "dataset": task["dataset"], "image": task["image"], "split": task.get("split"), "ground_truth": task["ground_truth"],
            "hints": task.get("hints", {}),
            "provenance": {"generator": model, "generator_version": served_model, "prompt_id": task.get("prompt_id") if pass_ == "explain" else ("blind_v2" if BLIND_V2 else "blind_v1"),
                           "conditioned_on": task.get("conditioned_on") if pass_ == "explain" else ["image"], "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")},
            "usage": usage, "pass": pass_}
    if pass_ == "explain":
        base["rationale"] = parsed; base["verification"] = {}
    else:
        base["blind"] = parsed
    if fail: base["failed"] = fail
    return base


def usage_dict(msg):
    u = getattr(msg, "usage", None)
    return {"input_tokens": getattr(u, "input_tokens", None), "output_tokens": getattr(u, "output_tokens", None)} if u else {}


def local_request(endpoint, params, timeout):
    """One chat completion against a vLLM OpenAI-compatible server with guided JSON decoding. Returns (text, finish_reason, usage, model)."""
    import requests
    img = params["messages"][0]["content"][0]["source"]; text = params["messages"][0]["content"][1]["text"]
    body = {"model": params["model"], "max_tokens": params["max_tokens"],
            "messages": [{"role": "system", "content": params["system"]},
                         {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:{img['media_type']};base64,{img['data']}"}},
                                                      {"type": "text", "text": text}]}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "rationale", "schema": params["output_config"]["format"]["schema"]}},
            "temperature": 0.2}
    r = requests.post(endpoint.rstrip("/") + "/chat/completions", json=body, timeout=timeout)
    r.raise_for_status(); j = r.json(); ch = j["choices"][0]
    u = j.get("usage") or {}
    return ch["message"]["content"], ch.get("finish_reason"), {"input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens")}, j.get("model")


def run_local(a, todo, out, max_tokens):
    import requests
    def one(task):
        params, _, _ = build_params(task, a.pass_, a.model, a.effort, a.data_root, max_tokens)
        try:
            text, finish, usage, served = local_request(a.endpoint, params, a.timeout)
        except requests.RequestException as e:
            return make_record(task, a.pass_, None, f"http:{type(e).__name__}:{str(e)[:120]}", a.model, None, {})
        if finish == "length": return make_record(task, a.pass_, None, "max_tokens", a.model, served, usage)
        try:
            parsed, fail = json.loads(text), None
        except Exception as e:
            parsed, fail = None, f"bad_json:{e}"
        return make_record(task, a.pass_, parsed, fail, a.model, served, usage)
    n_ok = n_fail = 0; t0 = time.time()
    with open(out, "a") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, t) for t in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            rec = fut.result(); f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            n_fail += bool(rec.get("failed")); n_ok += not rec.get("failed")
            if k % 20 == 0 or k == len(todo): print(json.dumps({"done": k, "ok": n_ok, "failed": n_fail, "elapsed_s": round(time.time() - t0), "per_s": round(k / max(time.time() - t0, 1e-6), 2)}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True); p.add_argument("--out", required=True)
    p.add_argument("--pass", dest="pass_", choices=["explain", "blind"], default="explain")
    p.add_argument("--mode", choices=["direct", "batch-submit", "batch-collect", "dry-run"], default="dry-run")
    p.add_argument("--model", default="claude-opus-5-5"); p.add_argument("--effort", default="medium")
    p.add_argument("--max-tokens", type=int, default=0, help="default 6000 for explain, 1500 for blind (thinking counts)")
    p.add_argument("--workers", type=int, default=6); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--data-root", default=str(ROOT / "data")); p.add_argument("--batch-bytes", type=int, default=180_000_000)
    p.add_argument("--no-fallbacks", action="store_true", help="direct mode: do not opt into server-side refusal fallbacks")
    p.add_argument("--backend", choices=["anthropic", "local"], default="anthropic", help="local = an OpenAI-compatible vLLM server (scripts/reasondata/serve_vllm.sh)")
    p.add_argument("--endpoint", default="http://127.0.0.1:8000/v1", help="local backend: server base URL")
    p.add_argument("--timeout", type=float, default=600.0, help="local backend: per-request timeout in seconds")
    p.add_argument("--blind-vocab", action="store_true", help="blind pass: append the taxonomy's leaf names to the prompt (prompt_id blind_v2)")
    a = p.parse_args(); globals()["BLIND_V2"] = bool(a.blind_vocab)
    max_tokens = a.max_tokens or (6000 if a.pass_ == "explain" else 1500)
    tasks = [json.loads(l) for l in open(a.tasks) if l.strip()]
    if a.limit: tasks = tasks[: a.limit]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            try: r = json.loads(l); done.add(r["id"]) if not r.get("failed") else None
            except Exception: pass
    todo = [t for t in tasks if t["id"] not in done]
    print(json.dumps({"tasks": len(tasks), "already_done": len(tasks) - len(todo), "todo": len(todo), "pass": a.pass_, "mode": a.mode, "model": a.model}), flush=True)

    if a.mode == "dry-run":
        params, size, nbytes = build_params(todo[0], a.pass_, a.model, a.effort, a.data_root, max_tokens)
        img_tok = size[0] * size[1] / 750; text_tok = len(params["system"]) / 4 + len(params["messages"][0]["content"][1]["text"]) / 4
        out_tok = 700 if a.pass_ == "explain" else 60; think_tok = 600 if a.effort != "low" else 250
        cin, cout = PRICE.get(a.model, (4.0, 20.0))
        per = ((img_tok + text_tok) * cin + (out_tok + think_tok) * cout) / 1e6
        print(json.dumps({"first_task": todo[0]["id"], "image_sent": size, "image_bytes": nbytes, "est_input_tokens": round(img_tok + text_tok),
                          "est_output_tokens": out_tok + think_tok, "est_usd_per_image_direct": round(per, 4), "est_usd_per_image_batch": round(per / 2, 4),
                          "est_usd_total_direct": round(per * len(todo), 2), "est_usd_total_batch": round(per * len(todo) / 2, 2)}, indent=1))
        print("--- prompt ---"); print(params["messages"][0]["content"][1]["text"]); return

    if a.backend == "local":
        if a.mode != "direct": raise SystemExit("the local backend supports --mode direct (the server batches requests itself)")
        run_local(a, todo, out, max_tokens); return

    import anthropic
    client = anthropic.Anthropic(max_retries=4)

    if a.mode == "direct":
        def one(task):
            params, _, _ = build_params(task, a.pass_, a.model, a.effort, a.data_root, max_tokens)
            try:
                if a.no_fallbacks:
                    msg = client.messages.create(**params)
                else:
                    msg = client.beta.messages.create(**params, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            except anthropic.RateLimitError as e:
                time.sleep(int(e.response.headers.get("retry-after", "30"))); msg = client.messages.create(**params)
            except (anthropic.BadRequestError, anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
                return make_record(task, a.pass_, None, f"api:{type(e).__name__}:{getattr(e, 'message', e)}", a.model, None, {})
            except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
                return make_record(task, a.pass_, None, f"api:{type(e).__name__}", a.model, None, {})
            parsed, fail = parse_message(msg)
            return make_record(task, a.pass_, parsed, fail, a.model, getattr(msg, "model", None), usage_dict(msg))
        n_ok = n_fail = 0; t0 = time.time()
        with open(out, "a") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(one, t): t["id"] for t in todo}
            for k, fut in enumerate(as_completed(futs), 1):
                rec = fut.result(); f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                n_fail += bool(rec.get("failed")); n_ok += not rec.get("failed")
                if k % 10 == 0 or k == len(todo): print(json.dumps({"done": k, "ok": n_ok, "failed": n_fail, "elapsed_s": round(time.time() - t0)}), flush=True)
        return

    state_path = out.with_suffix(out.suffix + ".batches.json")
    if a.mode == "batch-submit":
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request
        state = json.load(open(state_path)) if state_path.exists() else {"batches": [], "ids": {}}
        pending = [t for t in todo if custom_id(t["id"], a.pass_) not in state["ids"]]
        chunk, size_acc = [], 0
        def flush():
            nonlocal chunk, size_acc
            if not chunk: return
            b = client.messages.batches.create(requests=chunk)
            state["batches"].append({"id": b.id, "n": len(chunk), "pass": a.pass_, "created": b.created_at.isoformat() if hasattr(b.created_at, "isoformat") else str(b.created_at)})
            json.dump(state, open(state_path, "w"), indent=1)
            print(json.dumps({"batch": b.id, "requests": len(chunk), "bytes": size_acc}), flush=True); chunk, size_acc = [], 0
        for t in pending:
            params, _, nbytes = build_params(t, a.pass_, a.model, a.effort, a.data_root, max_tokens)
            cid = custom_id(t["id"], a.pass_); state["ids"][cid] = t["id"]
            chunk.append(Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**params))); size_acc += int(nbytes * 1.37) + 4000
            if len(chunk) >= 20000 or size_acc >= a.batch_bytes: flush()
        flush(); json.dump(state, open(state_path, "w"), indent=1)
        print(json.dumps({"submitted_requests": len(pending), "batches_total": len(state["batches"]), "state": str(state_path)})); return

    if a.mode == "batch-collect":
        state = json.load(open(state_path)); by_id = {t["id"]: t for t in tasks}
        n_ok = n_fail = n_wait = 0
        with open(out, "a") as f:
            for b in state["batches"]:
                if b.get("collected") or b.get("pass") != a.pass_: continue
                info = client.messages.batches.retrieve(b["id"])
                if info.processing_status != "ended":
                    n_wait += 1; print(json.dumps({"batch": b["id"], "status": info.processing_status, "processing": info.request_counts.processing}), flush=True); continue
                for res in client.messages.batches.results(b["id"]):
                    tid = state["ids"].get(res.custom_id); task = by_id.get(tid)
                    if task is None or tid in done: continue
                    if res.result.type == "succeeded":
                        parsed, fail = parse_message(res.result.message)
                        rec = make_record(task, a.pass_, parsed, fail, a.model, getattr(res.result.message, "model", None), usage_dict(res.result.message))
                    else:
                        rec = make_record(task, a.pass_, None, f"batch:{res.result.type}", a.model, None, {})
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n_fail += bool(rec.get("failed")); n_ok += not rec.get("failed")
                b["collected"] = True; json.dump(state, open(state_path, "w"), indent=1)
        print(json.dumps({"collected_ok": n_ok, "collected_failed": n_fail, "batches_still_running": n_wait}))


if __name__ == "__main__":
    main()
