"""Reranker model choice on the DEV split (never the gold set): hybrid top 20 vs hybrid + cross-encoder.

Owner: AI / LLM Engineer (Asiye Nur Aslan). Behind report Section 3, "Reranker: which cross-encoder".

What it measures, for each cross-encoder in CONFIGS:
    the 184 dev CVs with at least one Good Fit (data.load_test_set("dev"), the dataset's ORIGINAL labels),
    the 71-job eval pool, hybrid_search top 20, then rerank.rerank() on those 20.
    Hit@5, Hit@10 and MRR over the 20 returned jobs, and the reranker time per CV.
    max_length is the token limit the script gives the cross-encoder for CV + job together.

The model choice was made on 26 Nov 2026 with the code of commit 8f1a50f (first reranker, before the
retrieval fixes of #21 and before MaxP in #24). To reproduce that state, run this script against a
checkout of 8f1a50f:

    git worktree add ../skillbridge-8f1a50f 8f1a50f
    python scripts/reranker_dev_check.py --src ../skillbridge-8f1a50f/src --out results

It works on later commits too, but then the retrieval and the reranker input differ, so the numbers do.
Outputs: <out>/reranker_dev.json (every number + device + commit) and <out>/reranker_dev.md, rewritten
after every model; --resume keeps the models already done and runs only the rest.

Warning: bge-reranker-v2-m3 at max_length 1,024 / 2,048 is heavy on an 8 GB laptop GPU. On 5 Dec 2026
the RTX 4060 laptop shut down twice right after loading it, so results/reranker_dev.* has only the
first two models.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# (cross-encoder, max_length given to it). 512 is the limit of the first two models;
# bge-reranker-v2-m3 accepts up to 8,192 tokens, so it was run with 1,024 and 2,048.
CONFIGS = [
    ("cross-encoder/ms-marco-MiniLM-L-6-v2", 512),
    ("BAAI/bge-reranker-base", 512),
    ("BAAI/bge-reranker-v2-m3", 1024),
    ("BAAI/bge-reranker-v2-m3", 2048),
]
RETRIEVE_K = 20


def device_info() -> dict:
    import torch
    info = {"platform": platform.platform(), "processor": platform.processor(),
            "python": sys.version.split()[0], "torch": torch.__version__,
            "torch_device": "cuda" if torch.cuda.is_available() else "cpu"}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def git_commit(src: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=src, capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001 - best effort
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[1] / "src"),
                    help="the src/ folder of the code to measure (default: this checkout)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--resume", action="store_true",
                    help="keep the rows already in <out>/reranker_dev.json (same commit) and run only the rest")
    args = ap.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out).resolve()
    sys.path.insert(0, str(src))

    from skillbridge import data, evaluate, rerank, retrieval
    from skillbridge.pipeline import Pipeline

    # At 8f1a50f evaluate.recall_at_k returned Hit@k; later it became true recall and hit_at_k was added.
    hit_at_k = getattr(evaluate, "hit_at_k", None) or evaluate.recall_at_k
    if hasattr(rerank, "STRATEGY"):
        rerank.STRATEGY = "full"   # later code: measure the first reranker's whole-text input

    pipe = Pipeline()
    dev = [q for q in data.load_test_set("dev") if q["relevant"]]
    candidates = []
    for q in dev:
        cv = pipe._clean(q["text"])
        candidates.append((cv, retrieval.hybrid_search(cv, pipe.jobs, pipe.index, RETRIEVE_K), set(q["relevant"])))

    def metrics(rankings):
        n = len(rankings)
        return {"hit@5": round(sum(hit_at_k(r, rel, 5) for r, rel in rankings) / n, 3),
                "hit@10": round(sum(hit_at_k(r, rel, 10) for r, rel in rankings) / n, 3),
                "mrr": round(sum(evaluate.reciprocal_rank(r, rel) for r, rel in rankings) / n, 3)}

    result = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": git_commit(src), "device": device_info(),
        "split": "dev (original dataset labels)", "n_cvs": len(dev), "pool": len(pipe.jobs),
        "retrieve_k": RETRIEVE_K,
        "hybrid": metrics([([j["id"] for j in c], rel) for _, c, rel in candidates]),
        "rerankers": [],
    }
    previous = out / "reranker_dev.json"
    if args.resume and previous.exists():
        old = json.loads(previous.read_text(encoding="utf-8"))
        if old.get("code_commit") == result["code_commit"] and old.get("hybrid") == result["hybrid"]:
            result["rerankers"] = old["rerankers"]
            result["resumed_from_run_at_utc"] = old["run_at_utc"]
            print(f"resuming: {len(old['rerankers'])} rows kept", flush=True)
    done = {(r["model"], r["max_length"]) for r in result["rerankers"]}
    for model, max_length in CONFIGS:
        if (model, max_length) in done:
            continue
        rerank.MODEL_NAME, rerank.MAX_LENGTH, rerank._model = model, max_length, None
        rerank.rerank(candidates[0][0], candidates[0][1])          # warm-up: loads the model, not timed
        rankings, seconds = [], 0.0
        for cv, cands, rel in candidates:
            s = time.perf_counter()
            ranked = rerank.rerank(cv, cands)
            seconds += time.perf_counter() - s
            rankings.append(([j["id"] for j in ranked], rel))
        row = {"model": model, "max_length": max_length, **metrics(rankings),
               "rerank_s_per_cv": round(seconds / len(candidates), 3)}
        result["rerankers"].append(row)
        print(json.dumps(row), flush=True)
        write_outputs(result, out)          # after every model, so a crash loses at most one model
        rerank._model = None                # free the GPU before the next model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    write_outputs(result, out)
    print(f"wrote {out / 'reranker_dev.md'}")


def write_outputs(result: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    result["rerankers"].sort(key=lambda r: [(m, n) for m, n in CONFIGS].index((r["model"], r["max_length"])))
    (out / "reranker_dev.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    d = result["device"]
    lines = [
        "# Reranker choice on the dev split",
        "",
        f"Run {result['run_at_utc']}, code commit `{result['code_commit']}`, "
        f"{d.get('gpu', d['processor'])} ({d['torch_device']}, torch {d['torch']}). "
        f"Script: `scripts/reranker_dev_check.py`.",
        "",
        f"Dev split: {result['n_cvs']} CVs with at least one Good Fit, the dataset's original labels "
        f"(not the team's gold labels); {result['pool']}-job pool; hybrid top {RETRIEVE_K}, then the cross-encoder. "
        "Hit@k and MRR over the 20 returned jobs. max_length = the token limit given to the cross-encoder "
        "for CV + job together. Reranker time per CV after one warm-up call; retrieval time not included.",
        "",
        "| Reranker | max_length | Hit@5 | Hit@10 | MRR | Rerank s / CV |",
        "|---|---|---|---|---|---|",
        f"| none (hybrid top 20) | – | {result['hybrid']['hit@5']:.3f} | {result['hybrid']['hit@10']:.3f} "
        f"| {result['hybrid']['mrr']:.3f} | – |",
    ]
    lines += [f"| {r['model']} | {r['max_length']} | {r['hit@5']:.3f} | {r['hit@10']:.3f} | {r['mrr']:.3f} "
              f"| {r['rerank_s_per_cv']:.3f} |" for r in result["rerankers"]]
    if "resumed_from_run_at_utc" in result:
        lines += ["", f"Resumed run: the rows already done in the run started {result['resumed_from_run_at_utc']} "
                      "were kept (same commit, same hybrid candidates); the timestamp above is the resume."]
    (out / "reranker_dev.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
