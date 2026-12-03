"""Evaluation: Hit@k, Recall@k, MRR, latency and cost on the gold test set.

Owner: Evaluation & Testing (Efe Muhammed Orhan)

Two runs, both from src/:

    python -m skillbridge.evaluate quality [--tag v2]
        Every method in pipeline.METHODS x the gold CVs that have at least one Good Fit.
        Hit@5/10, Recall@5/10, MRR@10 and latency (explanations off, strict=True).
        One warm-up query per method is run first and not counted. With --tag the
        files are named quality_<tag>.*, so an earlier run is never overwritten.

    python -m skillbridge.evaluate rescore --from results/quality_per_cv.csv --tag v1
        Recomputes all metrics (adds Recall@k) from the rankings an earlier run saved.
        Nothing is re-run, so the earlier numbers stay exactly as measured.

    python -m skillbridge.evaluate cost [--method m] --price-in X --price-out Y
        One method (default pipeline.DEFAULT_METHOD) with explanations on, for N gold CVs (default 10, 5 explanations each),
        with a pause between CVs (free-tier rate limit). Token counts come from
        explain.get_usage(); prices are USD per 1M tokens, copied by hand from Google's
        Gemini API pricing page (write the access date in the report). Without prices
        only the token counts are reported.

    python -m skillbridge.evaluate pool --from ../results/quality_per_cv.csv
        Pool bias check, no re-run: share of each method's top k that no reviewer
        labelled (unjudged@5/10). The gold pool came from the BM25 and dense top 5,
        and an unjudged job counts as not Good Fit, so a method that surfaces many
        unjudged jobs is under-scored. Writes results/pool_bias.{json,md}.

Outputs go to results/ (repo root): CSV/JSON with every number plus the device the run
was made on, and per-CV rankings for picking a failure example. Every number in the
report must come from these files.

Metric definitions (all on the top 10 returned jobs, averaged over CVs):
    Hit@k    = 1 if any Good Fit job is in the top k, else 0
    Recall@k = (Good Fit jobs in the top k) / (all Good Fit jobs of that CV)
    MRR@10   = 1 / rank of the first Good Fit job (0 if none in the top 10)
    Unjudged@k = share of the top k with no gold label for that CV (pool command)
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
# Fallback only; the real list is pipeline.METHODS (new methods are picked up there).
METHODS = ("tfidf", "bm25", "dense", "hybrid", "hybrid_rerank")
TOP_K = 10                 # ranking depth used for every metric
EXPLANATIONS_PER_QUERY = 5  # the app explains its top 5


# --------------------------------------------------------------------------- #
# Metrics (contract: do not change these two signatures)
# --------------------------------------------------------------------------- #

def recall_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    """Share of the relevant jobs that appear in the top k (0.0 if there are none)."""
    if not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & set(relevant_ids)) / len(relevant_ids)


def hit_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    """1.0 if any relevant job is in the top k, else 0.0."""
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


def unjudged_at_k(ranked_ids: list, judged_ids: set, k: int) -> float:
    """Share of the top k that has no gold label (0.0 for an empty list)."""
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(1 for job_id in top if job_id not in judged_ids) / len(top)


def summarize(rows: list[dict]) -> dict:
    """Mean metrics and latency over per-CV rows of one method."""
    secs = [r["seconds"] for r in rows]
    return {
        "n_cvs": len(rows),
        "hit@5": statistics.fmean(r["hit@5"] for r in rows),
        "hit@10": statistics.fmean(r["hit@10"] for r in rows),
        "recall@5": statistics.fmean(r["recall@5"] for r in rows),
        "recall@10": statistics.fmean(r["recall@10"] for r in rows),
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


def score_row(cv_id: str, ids: list, relevant: set, seconds: float, fallbacks=()) -> dict:
    """All metrics for one CV's ranking."""
    return {
        "cv_id": cv_id,
        "hit@5": hit_at_k(ids, relevant, 5),
        "hit@10": hit_at_k(ids, relevant, 10),
        "recall@5": recall_at_k(ids, relevant, 5),
        "recall@10": recall_at_k(ids, relevant, 10),
        "rr": reciprocal_rank(ids, relevant),
        "first_good_rank": first_relevant_rank(ids, relevant),
        "n_good": len(relevant),
        "seconds": seconds,
        "top10": list(ids),
        "fallbacks": list(fallbacks),
    }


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
            rows.append(score_row(q["id"], ids, set(q["relevant"]), r.timings["total"], r.fallbacks))
        out[method] = {"summary": summarize(rows), "rows": rows}
        s = out[method]["summary"]
        log.info("%-14s Hit@5 %.3f  Recall@5 %.3f  MRR %.3f  %.3f s/query",
                 method, s["hit@5"], s["recall@5"], s["mrr@10"], s["latency_mean_s"])
    return out


def run_cost(pipeline, queries: list[dict], pause_s: float = 20.0, warmup: bool = True,
             sleep=time.sleep, tries: int = 3, fail_wait_s: float = 60.0,
             method: str = "hybrid_rerank") -> dict:
    """`method` with explanations on; token usage and end-to-end latency per query.

    A CV whose explanations fail (Gemini 503 busy / 504 timeout) is retried after
    fail_wait_s, up to `tries` times. Only complete CVs (all 5 explanations) count for
    latency. Token means are per successful Gemini call (explain.get_usage), so the
    successful calls of a failed attempt do not bias them; failed attempts are listed.
    """
    from . import explain
    if warmup and queries:  # model load + first API connection; tokens are reset afterwards
        pipeline.match(queries[0]["text"], method=method, with_explanations=True, strict=True)
        sleep(pause_s)
    explain.reset_usage()
    rows, failed_attempts = [], []
    for i, q in enumerate(queries):
        for attempt in range(1, tries + 1):
            r = pipeline.match(q["text"], method=method, with_explanations=True, strict=True)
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
    return {"method": method, "usage": usage, "rows": rows,
            "latency_mean_s": statistics.fmean(secs) if secs else 0.0,
            "latency_median_s": statistics.median(secs) if secs else 0.0}


def rescore(per_cv_csv: Path, queries: list[dict]) -> dict:
    """Recompute every metric from the rankings saved by an earlier quality run."""
    relevant = {q["id"]: set(q["relevant"]) for q in queries}
    out: dict = {}
    with open(per_cv_csv, newline="") as f:
        for rec in csv.DictReader(f):
            if rec["cv_id"] not in relevant:
                raise SystemExit(f"{rec['cv_id']} is not in the current gold set; labels changed?")
            row = score_row(rec["cv_id"], rec["top10"].split(), relevant[rec["cv_id"]],
                            float(rec["seconds"]), [x for x in rec.get("fallbacks", "").split("; ") if x])
            out.setdefault(rec["method"], {"rows": []})["rows"].append(row)
    for v in out.values():
        v["summary"] = summarize(v["rows"])
    return out


GOLD_LABELS = REPO_ROOT / "data" / "gold" / "gold_labels.csv"


def pool_bias(per_cv_csv: Path, labels_csv: Path = GOLD_LABELS, ks=(5, 10)) -> dict:
    """Mean unjudged@k per method, from the rankings an earlier quality run saved."""
    judged: dict[str, set] = {}
    with open(labels_csv, newline="") as f:
        for rec in csv.DictReader(f):
            judged.setdefault(rec["cv_id"], set()).add(rec["job_id"])
    per_method: dict[str, list] = {}
    with open(per_cv_csv, newline="") as f:
        for rec in csv.DictReader(f):
            if rec["cv_id"] not in judged:
                raise SystemExit(f"{rec['cv_id']} has no gold labels; wrong file?")
            ids = rec["top10"].split()
            per_method.setdefault(rec["method"], []).append(
                {f"unjudged@{k}": unjudged_at_k(ids, judged[rec["cv_id"]], k) for k in ks})
    return {m: {"n_cvs": len(rows),
                **{f"unjudged@{k}": statistics.fmean(r[f"unjudged@{k}"] for r in rows) for k in ks}}
            for m, rows in per_method.items()}


def write_pool(res: dict, out_dir: Path, src_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _meta()
    with open(out_dir / "pool_bias.json", "w") as f:
        json.dump({**meta, "source": src_name, "labels": "data/gold/gold_labels.csv",
                   "methods": res}, f, indent=2)
    lines = [f"Source: {src_name} (no re-run); labels data/gold/gold_labels.csv; "
             f"commit {meta['git_commit']}; {meta['run_at_utc']}", "",
             "Share of the top k with no gold label (counted as not Good Fit in every metric).", "",
             "| Method | Unjudged@5 | Unjudged@10 | CVs |", "|---|---|---|---|"]
    for m, s in res.items():
        lines.append(f"| {m} | {s['unjudged@5']:.3f} | {s['unjudged@10']:.3f} | {s['n_cvs']} |")
    (out_dir / "pool_bias.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def _meta() -> dict:
    return {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit(), "device": device_info()}


def write_quality(res: dict, out_dir: Path, tag: str = "", note: str = "") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"quality_{tag}" if tag else "quality"
    meta = _meta()
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump({**meta, "top_k": TOP_K, "note": note,
                   "methods": {m: v["summary"] for m, v in res.items()}}, f, indent=2)
    with open(out_dir / f"{name}_per_cv.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "cv_id", "n_good", "first_good_rank", "hit@5", "hit@10",
                    "recall@5", "recall@10", "rr", "seconds", "top10", "fallbacks"])
        for m, v in res.items():
            for r in v["rows"]:
                w.writerow([m, r["cv_id"], r["n_good"], r["first_good_rank"] or "", r["hit@5"],
                            r["hit@10"], round(r["recall@5"], 4), round(r["recall@10"], 4),
                            round(r["rr"], 4), round(r["seconds"], 4),
                            " ".join(r["top10"]), "; ".join(r["fallbacks"])])
    lines = [f"Device: {meta['device'].get('cpu_model') or meta['device']['machine']}, "
             f"torch device {meta['device']['torch_device']}; commit {meta['git_commit']}; "
             f"{meta['run_at_utc']}" + (f"; {note}" if note else ""), "",
             "| Method | Hit@5 | Hit@10 | Recall@5 | Recall@10 | MRR@10 | Latency mean (s) | Latency median (s) | CVs |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m, v in res.items():
        s = v["summary"]
        lines.append(f"| {m} | {s['hit@5']:.3f} | {s['hit@10']:.3f} | {s['recall@5']:.3f} | "
                     f"{s['recall@10']:.3f} | {s['mrr@10']:.3f} | {s['latency_mean_s']:.3f} | "
                     f"{s['latency_median_s']:.3f} | {s['n_cvs']} |")
    (out_dir / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def write_cost(res: dict, out_dir: Path, price_in: float | None, price_out: float | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_call = res["usage"]["per_call"]
    cost = (cost_per_query(per_call, price_in, price_out)
            if price_in is not None and price_out is not None else None)
    payload = {**_meta(), "method": res.get("method", "hybrid_rerank"), "explanations_per_query": EXPLANATIONS_PER_QUERY,
               "n_cvs": len(res["rows"]), "usage": res["usage"],
               "latency_mean_s": res["latency_mean_s"], "latency_median_s": res["latency_median_s"],
               "price_in_usd_per_1m": price_in, "price_out_usd_per_1m": price_out,
               "cost_per_query_usd": cost, "rows": res["rows"]}
    with open(out_dir / "cost.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"method {payload['method']}")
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
    q = sub.add_parser("quality", help="Hit@k, Recall@k, MRR, latency for every method")
    q.add_argument("--methods", nargs="+", help="default: all of pipeline.METHODS")
    q.add_argument("--tag", default="", help="suffix for the output files, e.g. v2")
    r = sub.add_parser("rescore", help="recompute metrics from an earlier run's per-CV CSV")
    r.add_argument("--from", dest="src", type=Path, required=True)
    r.add_argument("--tag", required=True, help="suffix for the output files, e.g. v1")
    pb = sub.add_parser("pool", help="unjudged@k per method from an earlier run's per-CV CSV")
    pb.add_argument("--from", dest="src", type=Path, required=True)
    c = sub.add_parser("cost", help="token cost and latency with explanations (uses the API)")
    c.add_argument("--method", help="default: pipeline.DEFAULT_METHOD")
    c.add_argument("--n", type=int, default=10, help="number of gold CVs (default 10)")
    c.add_argument("--pause", type=float, default=20.0, help="seconds between CVs (default 20)")
    c.add_argument("--price-in", type=float, help="USD per 1M input tokens (Google pricing page)")
    c.add_argument("--price-out", type=float, help="USD per 1M output tokens (Google pricing page)")
    for p in (q, r, pb, c):
        p.add_argument("--out", type=Path, default=RESULTS_DIR)
        p.add_argument("--allow-unverified", action="store_true",
                       help="debug only: run on the original labels if gold_labels.csv is missing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "pool":  # reads files only: no models, no API
        write_pool(pool_bias(args.src), args.out, args.src.name)
        return

    queries = gold_queries(require_verified=not args.allow_unverified)
    log.info("%d gold CVs with at least one Good Fit", len(queries))

    if args.cmd == "rescore":
        write_quality(rescore(args.src, queries), args.out, args.tag,
                      note=f"rescored from {args.src.name} (no re-run; latency as measured then)")
        return

    from .pipeline import DEFAULT_METHOD, METHODS as PIPELINE_METHODS, Pipeline
    pipe = Pipeline()
    if pipe.fallbacks:
        raise SystemExit(f"pipeline started with fallbacks {pipe.fallbacks}; fix before measuring")

    if args.cmd == "quality":
        methods = args.methods or list(PIPELINE_METHODS)
        unknown = [m for m in methods if m not in PIPELINE_METHODS]
        if unknown:
            raise SystemExit(f"unknown methods {unknown}; pipeline has {PIPELINE_METHODS}")
        write_quality(run_quality(pipe, queries, methods), args.out, args.tag)
    else:
        method = args.method or DEFAULT_METHOD
        if method not in PIPELINE_METHODS:
            raise SystemExit(f"unknown method {method}; pipeline has {PIPELINE_METHODS}")
        res = run_cost(pipe, queries[:args.n], pause_s=args.pause, method=method)
        write_cost(res, args.out, args.price_in, args.price_out)


if __name__ == "__main__":
    main()
