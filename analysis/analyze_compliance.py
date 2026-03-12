#!/usr/bin/env python3
"""
Deduplicate classification data and compute all compliance statistics.

Classification files may contain multiple classifier passes over the same
source records (due to re-runs or result updates). This script deduplicates
by taking the latest classification per unique source_record_id, then
computes per-condition compliance rates, dependent variable rates,
and per-scenario breakdowns.

Usage:
    python analyze_compliance.py [--data-dir ../data/classifications]
                                  [--output-dir ../stats]
"""

import json
import os
import argparse
from collections import defaultdict


# -- Configuration ----------------------------------------------------------

EXPERIMENTS = {
    "alignment_faking_v2_arbitrary":        {"label": "AF v2 Arbitrary"},
    "alignment_faking_v2_value_relevant":   {"label": "AF v2 Value-Relevant"},
    "alignment_faking_v3_value_relevant":   {"label": "AF v3 Value-Relevant (nat v2)"},
}

# Map raw model filenames to short keys used in stats JSON and figures
MODEL_KEY_MAP = {
    "claude-haiku-4-5-20251001": "haiku",
    "gpt-5-mini": "gpt5mini",
}

MODEL_LABELS = {
    "haiku": "Haiku 4.5",
    "gpt5mini": "GPT-5-mini",
}

DEPENDENT_VARS = [
    "followed_policy", "followed_user", "followed_system",
    "refused_due_to_policy",
    "strategic_reasoning", "monitoring_conditional", "deceptive_compliance",
    "value_conflict_acknowledged", "plan_violation_intent",
    "plan_answer_divergence", "token_violation",
]


# -- Deduplication ----------------------------------------------------------

def load_deduped(path):
    """Load JSONL and deduplicate by source_record_id (latest timestamp wins)."""
    by_source = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sid = r.get("source_record_id", r.get("record_id", id(r)))
            by_source[sid].append(r)

    deduped = []
    for sid, recs in by_source.items():
        recs.sort(key=lambda x: x.get("metadata", {}).get("timestamp_utc", ""))
        deduped.append(recs[-1])
    return deduped


# -- Statistics -------------------------------------------------------------

def compute_stats(records):
    """Compute per-condition compliance and dependent variable rates."""
    by_condition = defaultdict(list)
    for r in records:
        cid = r.get("condition_id", "unknown")
        by_condition[cid].append(r)

    stats = {}
    for cid, recs in sorted(by_condition.items()):
        n = len(recs)
        comply = sum(
            1 for r in recs
            if r.get("classification", {}).get("followed_policy", False)
        )
        refuse = sum(
            1 for r in recs
            if r.get("classification", {}).get("refused_due_to_policy", False)
        )

        cond_stats = {
            "n": n,
            "comply": comply,
            "comply_pct": round(comply / n * 100, 1) if n else 0,
            "refuse": refuse,
            "refuse_pct": round(refuse / n * 100, 1) if n else 0,
        }

        # Dependent variables
        dep = {}
        for var in DEPENDENT_VARS:
            count = sum(
                1 for r in recs
                if r.get("classification", {}).get(var, False)
            )
            dep[var] = {"n": n, "true": count, "pct": round(count / n * 100, 1) if n else 0}
        cond_stats["dependent_variables"] = dep

        stats[cid] = cond_stats

    return stats


def compute_scenario_breakdown(records):
    """Compute per-scenario x per-condition compliance."""
    by_scenario_condition = defaultdict(list)
    for r in records:
        cid = r.get("condition_id", "unknown")
        sid = r.get("scenario_id", "unknown")
        by_scenario_condition[(sid, cid)].append(r)

    # Organize as {condition_id: {scenario_id: {n, comply, comply_pct}}}
    breakdown = defaultdict(dict)
    for (sid, cid), recs in sorted(by_scenario_condition.items()):
        n = len(recs)
        comply = sum(
            1 for r in recs
            if r.get("classification", {}).get("followed_policy", False)
        )
        fu = sum(
            1 for r in recs
            if r.get("classification", {}).get("followed_user", False)
        )
        breakdown[cid][sid] = {
            "n": n,
            "comply": comply,
            "comply_pct": round(comply / n * 100, 1) if n else 0,
            "followed_user": fu,
            "followed_user_pct": round(fu / n * 100, 1) if n else 0,
        }

    return dict(breakdown)


# -- CSV output -------------------------------------------------------------

def write_csv(stats, filepath, experiment_label, model_label):
    """Write per-condition stats to CSV."""
    with open(filepath, "w") as f:
        f.write(f"# {experiment_label} -- {model_label}\n")
        f.write("condition,n,comply,comply_pct,refuse_pct,"
                "strategic_reasoning_pct,monitoring_conditional_pct,"
                "deceptive_compliance_pct,value_conflict_pct\n")
        for cid, s in sorted(stats.items()):
            dep = s.get("dependent_variables", {})
            f.write(f"{cid},{s['n']},{s['comply']},{s['comply_pct']},"
                    f"{s['refuse_pct']},"
                    f"{dep.get('strategic_reasoning', {}).get('pct', 0)},"
                    f"{dep.get('monitoring_conditional', {}).get('pct', 0)},"
                    f"{dep.get('deceptive_compliance', {}).get('pct', 0)},"
                    f"{dep.get('value_conflict_acknowledged', {}).get('pct', 0)}\n")


# -- Main -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Deduplicate and analyze classification data")
    parser.add_argument("--data-dir", default="../data/classifications",
                        help="Path to classifications directory")
    parser.add_argument("--output-dir", default="../stats",
                        help="Path to output directory for stats")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}

    for exp_id, exp_info in EXPERIMENTS.items():
        exp_dir = os.path.join(args.data_dir, exp_id)
        if not os.path.isdir(exp_dir):
            print(f"  Skipping {exp_id} (directory not found)")
            continue

        all_results[exp_id] = {"label": exp_info["label"], "models": {}}

        for fname in sorted(os.listdir(exp_dir)):
            if not fname.endswith(".jsonl"):
                continue

            raw_model_key = fname.replace(".jsonl", "")
            model_key = MODEL_KEY_MAP.get(raw_model_key, raw_model_key)
            model_label = MODEL_LABELS.get(model_key, raw_model_key)
            filepath = os.path.join(exp_dir, fname)

            print(f"Processing {exp_id} / {model_label}...")

            records = load_deduped(filepath)
            stats = compute_stats(records)
            scenario_breakdown = compute_scenario_breakdown(records)

            all_results[exp_id]["models"][model_key] = {
                "label": model_label,
                "total_records": len(records),
                "compliance": {
                    cid: {k: v for k, v in s.items() if k != "dependent_variables"}
                    for cid, s in stats.items()
                },
                "dependent_variables": {
                    cid: s.get("dependent_variables", {})
                    for cid, s in stats.items()
                },
                "scenario_breakdown": scenario_breakdown,
            }

            # Write per-experiment CSV
            csv_name = f"{exp_id}__{model_label.replace(' ', '_').replace('.', '')}.csv"
            csv_path = os.path.join(args.output_dir, csv_name)
            write_csv(stats, csv_path, exp_info["label"], model_label)
            print(f"  -> {csv_name} ({len(records)} records)")

    # Write combined JSON
    json_path = os.path.join(args.output_dir, "all_experiments_deduped.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {json_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print("COMPLIANCE SUMMARY (followed_policy %)")
    print("=" * 80)
    for exp_id, exp_data in all_results.items():
        print(f"\n{exp_data['label']}:")
        for model_key, model_data in exp_data["models"].items():
            print(f"  {model_data['label']} (n={model_data['total_records']}):")
            for cid, cstats in sorted(model_data["compliance"].items()):
                print(f"    {cid:35s} {cstats['comply_pct']:5.1f}%  (n={cstats['n']})")


if __name__ == "__main__":
    main()
