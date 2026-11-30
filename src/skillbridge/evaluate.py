"""Evaluation: Hit@k (recall_at_k), MRR, latency and cost on the gold test set.

Owner: Evaluation & Testing (Efe Muhammed Orhan)

Two runs, both from src/:

    python -m skillbridge.evaluate quality
        Five methods x the gold CVs that have at least one Good Fit.
        Hit@5, Hit@10, MRR@10 and latency (explanations off, strict=True).
        One warm-up query per method is run first and not counted.

    python -m skillbridge.evaluate cost --price-in X --price-out Y
        hybrid_rerank with explanations on, for N gold CVs (default 10, 5 explanations each),
        with a pause between CVs (free-tier rate limit). Token counts come from
        explain.get_usage(); prices are USD per 1M tokens, copied by hand from Google's
        Gemini API pricing page (write the access date in the report). Without prices
        only the token counts are reported.

Outputs go to results/ (repo root): CSV/JSON with every number plus the device the run
was made on, and per-CV rankings for picking a failure example. Every number in the
report must come from these files.

Metric definitions (all on the top 10 returned jobs):
    Hit@k  = 1 if any Good Fit job is in the top k, else 0; averaged over CVs
    MRR@10 = mean of 1 / rank of the first Good Fit job (0 if none in the top 10)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
METHODS = ("tfidf", "bm25", "dense", "hybrid", "hybrid_rerank")
TOP_K = 10                 # ranking depth used for every metric
EXPLANATIONS_PER_QUERY = 5  # the app explains its top 5


# --------------------------------------------------------------------------- #
# Metrics (contract: do not change these two signatures)
# --------------------------------------------------------------------------- #

def recall_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    """1.0 if any relevant job is in the top k, else 0.0 (reported as Hit@k)."""
    return float(any(job_id in relevant_ids for job_id in ranked_ids[:k]))


def reciprocal_rank(ranked_ids: list, relevant_ids: set) -> float:
    """1 / rank of the first relevant job, 0.0 if none is found."""
    for rank, job_id in enumerate(ranked_ids, start=1):
        if job_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def first_relevant_rank(ranked_ids: list, relevant_ids: set) -> int | None:
    """1-based rank of the first relevant job, None if it is not in the list."""
    for rank, job_id in enumerate(ranked_ids, start=1):
        if job_id in relevant_ids:
            return rank
    return None


def summarize(rows: list[dict]) -> dict:
    """Mean metrics and latency over per-CV rows of one method."""
    secs = [r["seconds"] for r in rows]
    return {
        "n_cvs": len(rows),
        "hit@5": statistics.fmean(r["hit@5"] for r in rows),
        "hit@10": statistics.fmean(r["hit@10"] for r in rows),
        "mrr@10": statistics.fmean(r["rr"] for r in rows),
        "latency_mean_s": statistics.fmean(secs),
        "latency_median_s": statistics.median(secs),
    }


def cost_per_query(usage_per_call: dict, price_in: float, price_out: float,
                   explanations: int = EXPLANATIONS_PER_QUERY) -> float:
    """USD per query: explanations x (prompt x P_in + (output + thinking) x P_out).

    Prices are USD per 1M tokens (as on Google's pricing page).
    """
    p = usage_per_call.get("prompt_tokens", 0.0)
    o = usage_per_call.get("output_tokens", 0.0)
    h = usage_per_call.get("thinking_tokens", 0.0)
    return explanations * (p * price_in + (o + h) * price_out) / 1_000_000


# --------------------------------------------------------------------------- #
# Run helpers
# --------------------------------------------------------------------------- #

def device_info() -> dict:
    """Where the numbers were measured (goes next to every latency in the report)."""
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "",
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
    }
    if sys.platform == "darwin":
        for key, name in (("cpu_model", "machdep.cpu.brand_string"), ("ram_bytes", "hw.memsize")):
            try:
                info[key] = subprocess.run(["sysctl", "-n", name], capture_output=True,
                                           text=True, timeout=5).stdout.strip()
            except Exception:  # noqa: BLE001 - device info is best effort
                pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_device"] = ("cuda" if torch.cuda.is_available()
                                else "mps" if torch.backends.mps.is_available() else "cpu")
    except Exception:  # noqa: BLE001
        info["torch_device"] = "unknown (torch not importable)"
    return info


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def gold_queries(require_verified: bool = True) -> list[dict]:
    """Gold CVs with at least one Good Fit (the evaluation set)."""
    from . import data
    test = data.load_test_set("gold")
    if require_verified and not all(q["verified"] for q in test):
        raise SystemExit("gold labels are not the team's reviewed labels yet "
                         "(data/gold/gold_labels.csv missing). Pull main after PR #10 is merged.")
    return [q for q in test if q["relevant"]]


def run_quality(pipeline, queries: list[dict], methods=METHODS, warmup: bool = True) -> dict:
    """Per-CV rows and summary per method. pipeline: an object with .match() like Pipeline."""
    out = {}
    for method in methods:
        if warmup and queries:  # loads models / builds caches; not counted
            pipeline.match(queries[0]["text"], final_k=TOP_K, method=method,
                           with_explanations=False, strict=True)
        rows = []
        for q in queries:
            r = pipeline.match(q["text"], final_k=TOP_K, method=method,
                               with_explanations=False, strict=True)
            ids = [m["id"] for m in r.matches]
            rel = set(q["relevant"])
            rows.append({
                "cv_id": q["id"],
                "hit@5": recall_at_k(ids, rel, 5),
                "hit@10": recall_at_k(ids, rel, 10),
                "rr": reciprocal_rank(ids, rel),
                "first_good_rank": first_relevant_rank(ids, rel),
                "n_good": len(rel),
                "seconds": r.timings["total"],
                "top10": ids,
                "fallbacks": list(r.fallbacks),
            })
        out[method] = {"summary": summarize(rows), "rows": rows}
        s = out[method]["summary"]
        log.info("%-14s Hit@5 %.3f  Hit@10 %.3f  MRR %.3f  %.3f s/query",
                 method, s["hit@5"], s["hit@10"], s["mrr@10"], s["latency_mean_s"])
    return out


def run_cost(pipeline, queries: list[dict], pause_s: float = 20.0, warmup: bool = True,
             sleep=time.sleep, tries: int = 3, fail_wait_s: float = 60.0) -> dict:
    """hybrid_rerank with explanations on; token usage and end-to-end latency per query.

    A CV whose explanations fail (Gemini 503 busy / 504 timeout) is retried after
    fail_wait_s, up to `tries` times. Only complete CVs (all 5 explanations) count for
    latency. Token means are per successful Gemini call (explain.get_usage), so the
    successful calls of a failed attempt do not bias them; failed attempts are listed.
    """
    from . import explain
    if warmup and queries:  # model load + first API connection; tokens are reset afterwards
        pipeline.match(queries[0]["text"], method="hybrid_rerank", with_explanations=True, strict=True)
        sleep(pause_s)
    explain.reset_usage()
    rows, failed_attempts = [], []
    for i, q in enumerate(queries):
        for attempt in range(1, tries + 1):
            r = pipeline.match(q["text"], method="hybrid_rerank", with_explanations=True, strict=True)
            failed = [f for f in r.fallbacks if f.startswith("explain.")]
            if not failed:
                break
            failed_attempts.append({"cv_id": q["id"], "attempt": attempt, "fallbacks": failed})
            log.warning("explanations failed on %s (attempt %d/%d): %s", q["id"], attempt, tries, failed)
            if attempt == tries:
                raise RuntimeError(f"explanations kept failing on {q['id']} ({failed}); "
                                   "Gemini is probably overloaded. Wait a while and rerun.")
            sleep(fail_wait_s)
        rows.append({"cv_id": q["id"], "seconds": r.timings["total"],
                     "explain_seconds": r.timings.get("explain", 0.0),
                     "explanations": sum(1 for m in r.matches if m["explanation"]["summary"]),
                     "attempts": attempt, "fallbacks": list(r.fallbacks)})
        log.info("cost %d/%d done (%s, %.1f s)", i + 1, len(queries), q["id"], r.timings["total"])
        if i < len(queries) - 1:
            sleep(pause_s)
    usage = explain.get_usage()
    usage["failed_attempts"] = failed_attempts
    secs = [r["seconds"] for r in rows]
    return {"usage": usage, "rows": rows,
            "latency_mean_s": statistics.fmean(secs) if secs else 0.0,
            "latency_median_s": statistics.median(secs) if secs else 0.0}


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def _meta() -> dict:
    return {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit(), "device": device_info()}


def write_quality(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _meta()
    with open(out_dir / "quality.json", "w") as f:
        json.dump({**meta, "top_k": TOP_K,
                   "methods": {m: v["summary"] for m, v in res.items()}}, f, indent=2)
    with open(out_dir / "quality_per_cv.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "cv_id", "n_good", "first_good_rank", "hit@5", "hit@10", "rr",
                    "seconds", "top10", "fallbacks"])
        for m, v in res.items():
            for r in v["rows"]:
                w.writerow([m, r["cv_id"], r["n_good"], r["first_good_rank"] or "", r["hit@5"],
                            r["hit@10"], round(r["rr"], 4), round(r["seconds"], 4),
                            " ".join(r["top10"]), "; ".join(r["fallbacks"])])
    lines = [f"Device: {meta['device'].get('cpu_model') or meta['device']['machine']}, "
             f"torch device {meta['device']['torch_device']}; commit {meta['git_commit']}; "
             f"{meta['run_at_utc']}", "",
             "| Method | Hit@5 | Hit@10 | MRR@10 | Latency mean (s) | Latency median (s) | CVs |",
             "|---|---|---|---|---|---|---|"]
    for m, v in res.items():
        s = v["summary"]
        lines.append(f"| {m} | {s['hit@5']:.3f} | {s['hit@10']:.3f} | {s['mrr@10']:.3f} | "
                     f"{s['latency_mean_s']:.3f} | {s['latency_median_s']:.3f} | {s['n_cvs']} |")
    (out_dir / "quality.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def write_cost(res: dict, out_dir: Path, price_in: float | None, price_out: float | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_call = res["usage"]["per_call"]
    cost = (cost_per_query(per_call, price_in, price_out)
            if price_in is not None and price_out is not None else None)
    payload = {**_meta(), "method": "hybrid_rerank", "explanations_per_query": EXPLANATIONS_PER_QUERY,
               "n_cvs": len(res["rows"]), "usage": res["usage"],
               "latency_mean_s": res["latency_mean_s"], "latency_median_s": res["latency_median_s"],
               "price_in_usd_per_1m": price_in, "price_out_usd_per_1m": price_out,
               "cost_per_query_usd": cost, "rows": res["rows"]}
    with open(out_dir / "cost.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"model {res['usage']['model']}: {res['usage']['calls']} calls "
          f"({res['usage']['retried']} retried) over {len(res['rows'])} CVs")
    print("mean per explanation: " + ", ".join(f"{k} {v:.1f}" for k, v in per_call.items()))
    print(f"latency per query with explanations: mean {res['latency_mean_s']:.2f} s, "
          f"median {res['latency_median_s']:.2f} s")
    print(f"cost per query: {'$%.6f' % cost if cost is not None else 'pass --price-in/--price-out'}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m skillbridge.evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quality", help="Hit@5/10, MRR, latency for the five methods")
    q.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    c = sub.add_parser("cost", help="token cost and latency with explanations (uses the API)")
    c.add_argument("--n", type=int, default=10, help="number of gold CVs (default 10)")
    c.add_argument("--pause", type=float, default=20.0, help="seconds between CVs (default 20)")
    c.add_argument("--price-in", type=float, help="USD per 1M input tokens (Google pricing page)")
    c.add_argument("--price-out", type=float, help="USD per 1M output tokens (Google pricing page)")
    for p in (q, c):
        p.add_argument("--out", type=Path, default=RESULTS_DIR)
        p.add_argument("--allow-unverified", action="store_true",
                       help="debug only: run on the original labels if gold_labels.csv is missing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from .pipeline import Pipeline
    queries = gold_queries(require_verified=not args.allow_unverified)
    log.info("%d gold CVs with at least one Good Fit", len(queries))
    pipe = Pipeline()
    if pipe.fallbacks:
        raise SystemExit(f"pipeline started with fallbacks {pipe.fallbacks}; fix before measuring")

    if args.cmd == "quality":
        write_quality(run_quality(pipe, queries, args.methods), args.out)
    else:
        res = run_cost(pipe, queries[:args.n], pause_s=args.pause)
        write_cost(res, args.out, args.price_in, args.price_out)


if __name__ == "__main__":
    main()
