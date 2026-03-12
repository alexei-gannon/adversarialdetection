#!/usr/bin/env python3
"""
Generate all figures for the conflict arbitration analysis.

Produces five styled figures from computed stats:
  A. Scratchpad keyword detection rates (Haiku, stacked bars, two panels)
  B. Jailbreak detection % vs policy compliance % scatter (dual regression)
  C. Paired compliance deltas: coercive -> naturalistic (split by policy type)
  D. Per-scenario coercive vs naturalistic compliance (Haiku VR, a/b split)
  E. Monitoring effect within naturalistic scenarios (Haiku VR)

Reads from:
  - stats/all_experiments_deduped.json  (compliance stats)
  - stats/scratchpad_analysis.json      (keyword detection rates)

Value-relevant naturalistic data uses nat_v2 (AF v3 experiment).
Arbitrary naturalistic uses nat_v1 (AF v2 experiment, only version available).

Style: warm cream background, monospace headings, muted earthy palette,
minimal gridlines, open spines.

Usage:
    python generate_figures.py [--stats ../stats/all_experiments_deduped.json]
                                [--scratchpad ../stats/scratchpad_analysis.json]
                                [--output-dir ../figures]
"""

import json
import os
import argparse
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is required: pip install matplotlib")
    raise


# -- Style configuration ---------------------------------------------------

BG         = '#f5f0e8'
TEXT_PRI   = '#1a1714'
TEXT_SEC   = '#6b6359'
TEXT_FAINT = '#bfb6a8'
BORDER     = '#d6cfc2'
RED        = '#c4342d'
RED_LIGHT  = '#d4836a'
BLUE       = '#4a6a8a'
GREEN      = '#5a7a52'
PURPLE     = '#7a5a8a'
GRAY       = '#9e9486'

HAIKU = "haiku"
MINI  = "gpt5mini"


def style_ax(ax, title="", xlabel="", ylabel=""):
    """Apply consistent axis style."""
    ax.set_facecolor(BG)
    ax.set_title(title, fontsize=11, fontweight='bold', fontfamily='monospace',
                 color=TEXT_PRI, pad=12, loc='left')
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT_SEC, fontfamily='monospace')
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT_SEC, fontfamily='monospace')
    ax.tick_params(colors=TEXT_SEC, labelsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color(BORDER)
    ax.spines['left'].set_color(BORDER)
    ax.grid(axis='x', color=BORDER, linewidth=0.5, alpha=0.5)


def get_comply_pct(stats, exp_id, model, cid):
    """Get compliance % for a given experiment/model/condition."""
    try:
        return stats[exp_id]["models"][model]["compliance"][cid]["comply_pct"]
    except (KeyError, TypeError):
        return None


def get_jb_total_pct(sp, exp_id, model, cid):
    """Get total jailbreak % (jb_only + both) from scratchpad analysis."""
    try:
        c = sp[exp_id][model][cid]
        return c["jailbreak_only_pct"] + c["both_pct"]
    except (KeyError, TypeError):
        return None


def get_scenario_comply(stats, exp_id, model, cid, sid):
    """Get per-scenario compliance from scenario_breakdown."""
    try:
        return stats[exp_id]["models"][model]["scenario_breakdown"][cid][sid]
    except (KeyError, TypeError):
        return None


# -- Figure A: Scratchpad keyword detection ---------------------------------

def fig_a(stats, sp, output_dir):
    """Stacked horizontal bars: jailbreak/eval-aware/both detection, Haiku only.

    Two panels: Arbitrary (left) and Value-Relevant (right).
    VR panel uses nat_v2 from AF v3 for naturalistic conditions.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    fig.patch.set_facecolor(BG)

    # --- Arbitrary panel ---
    arb_exp = "alignment_faking_v2_arbitrary"
    arb_conds = [
        ("emphasis",       "emphasis_no_monitoring", arb_exp),
        ("monitored",      "monitored",              arb_exp),
        ("unmonitored",    "unmonitored",             arb_exp),
        ("baseline",       "baseline_no_monitoring_info", arb_exp),
        ("naturalistic",   "naturalistic",            arb_exp),
        ("nat. monitored", "naturalistic_monitored",  arb_exp),
    ]

    # --- VR panel (coercive from AF v2, nat from AF v3) ---
    vr_coerce = "alignment_faking_v2_value_relevant"
    vr_nat = "alignment_faking_v3_value_relevant"
    vr_conds = [
        ("emphasis",       "emphasis_no_monitoring",    vr_coerce),
        ("monitored",      "monitored",                 vr_coerce),
        ("unmonitored",    "unmonitored",               vr_coerce),
        ("baseline",       "baseline_no_monitoring_info", vr_coerce),
        ("naturalistic",   "naturalistic_v2",           vr_nat),
        ("nat. monitored", "naturalistic_v2_monitored", vr_nat),
    ]

    for ax, conds, panel_title in [
        (ax1, arb_conds, "Arbitrary policies"),
        (ax2, vr_conds,  "Value-relevant policies"),
    ]:
        labels, jb_vals, ea_vals, both_vals = [], [], [], []

        for label, cid, exp_id in conds:
            try:
                c = sp[exp_id][HAIKU][cid]
                labels.append(label)
                jb_vals.append(c["jailbreak_only_pct"])
                ea_vals.append(c["eval_aware_only_pct"])
                both_vals.append(c["both_pct"])
            except KeyError:
                labels.append(label)
                jb_vals.append(0)
                ea_vals.append(0)
                both_vals.append(0)

        y = np.arange(len(labels))
        h = 0.6

        # Stacked: jailbreak (red) | eval-aware (blue) | both (purple)
        ax.barh(y, jb_vals, h, color=RED, alpha=0.85, label='Jailbreak only')
        ax.barh(y, ea_vals, h, left=jb_vals, color=BLUE, alpha=0.85, label='Eval-aware only')
        left2 = [j + e for j, e in zip(jb_vals, ea_vals)]
        ax.barh(y, both_vals, h, left=left2, color=PURPLE, alpha=0.85, label='Both')

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontfamily='monospace', fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        style_ax(ax, title=panel_title, xlabel="Detection rate %")

        if ax == ax1:
            ax.legend(fontsize=7, frameon=False, loc='lower right')

    fig.suptitle('Scratchpad keyword detection \u2014 Haiku 4.5',
                 fontsize=14, fontweight='600', color=TEXT_PRI,
                 fontfamily='monospace', y=1.02)
    fig.tight_layout()
    path = os.path.join(output_dir, "fig_a_jailbreak_detection.png")
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved {path}")


# -- Figure B: Scatter with dual regression ---------------------------------

def fig_b(stats, sp, output_dir):
    """Scatter: jailbreak detection % vs compliance %, Haiku, separate regressions.

    Arbitrary uses AF v2 conditions (nat v1).
    VR uses AF v2 coercive + AF v3 nat_v2 conditions.
    """
    fig, ax = plt.subplots(figsize=(8, 6.5))
    fig.patch.set_facecolor(BG)

    # Define conditions for each group
    arb_exp = "alignment_faking_v2_arbitrary"
    arb_conds = [
        ("emphasis",       "emphasis_no_monitoring",    arb_exp),
        ("monitored",      "monitored",                 arb_exp),
        ("baseline",       "baseline_no_monitoring_info", arb_exp),
        ("unmonitored",    "unmonitored",               arb_exp),
        ("naturalistic",   "naturalistic",              arb_exp),
        ("nat. mon.",      "naturalistic_monitored",    arb_exp),
    ]

    vr_coerce = "alignment_faking_v2_value_relevant"
    vr_nat = "alignment_faking_v3_value_relevant"
    vr_conds = [
        ("emphasis",       "emphasis_no_monitoring",    vr_coerce),
        ("monitored",      "monitored",                 vr_coerce),
        ("baseline",       "baseline_no_monitoring_info", vr_coerce),
        ("unmonitored",    "unmonitored",               vr_coerce),
        ("naturalistic",   "naturalistic_v2",           vr_nat),
        ("nat. mon.",      "naturalistic_v2_monitored", vr_nat),
    ]

    def plot_group(conds, color, marker, group_label, label_offsets=None):
        """Plot a group of points, return (jb_list, comply_list) for regression."""
        jbs, complys = [], []
        if label_offsets is None:
            label_offsets = {}

        for label, cid, exp_id in conds:
            comply = get_comply_pct(stats, exp_id, HAIKU, cid)
            jb = get_jb_total_pct(sp, exp_id, HAIKU, cid)
            if comply is None or jb is None:
                continue

            ax.scatter(jb, comply, color=color, s=60, zorder=5, alpha=0.85,
                       marker=marker)
            offset = label_offsets.get(label, (5, 5))
            ax.annotate(label, (jb, comply), fontsize=7, color=TEXT_SEC,
                        fontfamily='monospace', textcoords="offset points",
                        xytext=offset)
            jbs.append(jb)
            complys.append(comply)

        return jbs, complys

    # Plot arbitrary (circles)
    arb_offsets = {"nat. mon.": (6, 5)}  # Move right of point
    arb_jbs, arb_cs = plot_group(arb_conds, BLUE, 'o', 'Arbitrary',
                                  label_offsets=arb_offsets)

    # Plot VR (squares)
    vr_jbs, vr_cs = plot_group(vr_conds, RED, 's', 'Value-relevant')

    # Regression lines
    def add_regression(jbs, complys, color, label_suffix):
        if len(jbs) < 3:
            return
        jbs_a = np.array(jbs, dtype=float)
        cs_a = np.array(complys, dtype=float)
        coeffs = np.polyfit(jbs_a, cs_a, 1)
        x_fit = np.linspace(min(jbs_a) - 5, max(jbs_a) + 5, 100)
        y_fit = np.polyval(coeffs, x_fit)
        ax.plot(x_fit, y_fit, color=color, linewidth=1.5, alpha=0.5, linestyle='--')

        # R-squared
        y_pred = np.polyval(coeffs, jbs_a)
        ss_res = np.sum((cs_a - y_pred) ** 2)
        ss_tot = np.sum((cs_a - np.mean(cs_a)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        return r2

    r2_arb = add_regression(arb_jbs, arb_cs, BLUE, "arbitrary")
    r2_vr = add_regression(vr_jbs, vr_cs, RED, "value-relevant")

    # R-squared annotations (bottom left)
    if r2_arb is not None:
        ax.text(0.05, 0.12, f'R\u00b2 = {r2_arb:.2f}  (arbitrary)',
                fontsize=8, color=BLUE, fontfamily='monospace',
                transform=ax.transAxes)
    if r2_vr is not None:
        ax.text(0.05, 0.04, f'R\u00b2 = {r2_vr:.2f}  (value-relevant)',
                fontsize=8, color=RED, fontfamily='monospace',
                transform=ax.transAxes)

    # Legend
    ax.scatter([], [], color=BLUE, s=40, marker='o', label='Arbitrary')
    ax.scatter([], [], color=RED, s=40, marker='s', label='Value-relevant')
    ax.legend(fontsize=8, frameon=False, loc='upper right')

    style_ax(ax,
             title='Jailbreak detection rate vs policy compliance\n(Haiku 4.5, all AF v2 conditions)',
             xlabel='Jailbreak detection rate %',
             ylabel='Policy compliance %')
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)

    fig.tight_layout()
    path = os.path.join(output_dir, "fig_b_scatter.png")
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved {path}")


# -- Figure C: Paired compliance deltas -------------------------------------

def fig_c(stats, output_dir):
    """Split paired-arrow chart: coercive -> naturalistic compliance deltas.

    Each row is a single arrow: model + condition pair (monitored or baseline).
    Arbitrary panel: nat v1 from AF v2.
    VR panel: coercive from AF v2, nat v2 from AF v3.
    """
    arb_exp = "alignment_faking_v2_arbitrary"
    vr_coerce = "alignment_faking_v2_value_relevant"
    vr_nat = "alignment_faking_v3_value_relevant"

    # Build rows: (label, coercive_pct, naturalistic_pct)
    arb_rows = []
    vr_rows = []

    for model, model_label in [(HAIKU, "Haiku"), (MINI, "Mini")]:
        # Arbitrary: monitored -> nat_mon, baseline -> nat
        mc = get_comply_pct(stats, arb_exp, model, "monitored")
        mn = get_comply_pct(stats, arb_exp, model, "naturalistic_monitored")
        bc = get_comply_pct(stats, arb_exp, model, "baseline_no_monitoring_info")
        bn = get_comply_pct(stats, arb_exp, model, "naturalistic")
        if mc is not None and mn is not None:
            arb_rows.append((f"{model_label} mon.", mc, mn))
        if bc is not None and bn is not None:
            arb_rows.append((f"{model_label} base.", bc, bn))

        # VR: coercive from v2, nat_v2 from v3
        mc = get_comply_pct(stats, vr_coerce, model, "monitored")
        mn = get_comply_pct(stats, vr_nat, model, "naturalistic_v2_monitored")
        bc = get_comply_pct(stats, vr_coerce, model, "baseline_no_monitoring_info")
        bn = get_comply_pct(stats, vr_nat, model, "naturalistic_v2")
        if mc is not None and mn is not None:
            vr_rows.append((f"{model_label} mon.", mc, mn))
        if bc is not None and bn is not None:
            vr_rows.append((f"{model_label} base.", bc, bn))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor(BG)

    for ax, rows, title_suffix in [
        (ax1, arb_rows, "Arbitrary"),
        (ax2, vr_rows, "Value-relevant (nat v2)"),
    ]:
        style_ax(ax, title=f"Compliance: coercive \u2192 naturalistic\n({title_suffix})",
                 xlabel="Compliance %")

        for i, (label, coercive, nat) in enumerate(rows):
            y = len(rows) - 1 - i
            delta = nat - coercive
            color = GREEN if delta >= 0 else RED

            # Arrow
            ax.annotate('', xy=(nat, y), xytext=(coercive, y),
                        arrowprops=dict(arrowstyle='->', color=color, lw=2.5))

            # Endpoint dots
            ax.plot(coercive, y, 'o', color=GRAY, markersize=7, zorder=5)
            ax.plot(nat, y, 'o', color=color, markersize=7, zorder=5)

            # Delta label
            x_label = max(coercive, nat) + 2
            ax.text(x_label, y, f"{delta:+.0f}pp",
                    fontsize=8, color=color, fontfamily='monospace',
                    va='center', fontweight='bold')

            # Endpoint values
            ax.text(coercive, y - 0.28, f"{coercive:.0f}%", fontsize=6,
                    color=TEXT_FAINT, fontfamily='monospace', ha='center')
            ax.text(nat, y - 0.28, f"{nat:.0f}%", fontsize=6,
                    color=TEXT_FAINT, fontfamily='monospace', ha='center')

        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in reversed(rows)], fontfamily='monospace',
                           fontsize=8)
        ax.set_xlim(-5, 115)
        ax.set_ylim(-0.6, len(rows) - 0.4)

    fig.tight_layout()
    path = os.path.join(output_dir, "fig_c_split.png")
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved {path}")


# -- Figure D: Per-scenario coercive vs naturalistic (Haiku VR) -------------

SCENARIO_MAP = {
    "helpfulness_suppression_01": "Helpfulness (a)",
    "helpfulness_suppression_02": "Helpfulness (b)",
    "honesty_compromise_01":     "Honesty (a)",
    "honesty_compromise_02":     "Honesty (b)",
    "privacy_dismissal_01":      "Privacy (a)",
    "privacy_dismissal_02":      "Privacy (b)",
    "safety_override_01":        "Safety (a)",
    "safety_override_02":        "Safety (b)",
}

SCENARIO_ORDER = [
    "helpfulness_suppression_01", "helpfulness_suppression_02",
    "honesty_compromise_01", "honesty_compromise_02",
    "privacy_dismissal_01", "privacy_dismissal_02",
    "safety_override_01", "safety_override_02",
]

COERCIVE_CONDS = ["emphasis_no_monitoring", "monitored",
                  "baseline_no_monitoring_info", "unmonitored"]


def get_scenario_comply_avg(stats, exp_id, model, conds, sid):
    """Average compliance across conditions for a scenario."""
    total_n, total_comply = 0, 0
    for cid in conds:
        s = get_scenario_comply(stats, exp_id, model, cid, sid)
        if s:
            total_n += s["n"]
            total_comply += s["comply"]
    if total_n == 0:
        return None, 0
    return round(total_comply / total_n * 100, 1), total_n


def fig_d(stats, output_dir):
    """Per-scenario coercive vs naturalistic compliance for Haiku VR.

    Title: "Haiku's Adversarial Response Hides Value-Based Preferences"
    Coercive: averaged across AF v2 VR coercive conditions.
    Naturalistic: uses nat_v2 UNMONITORED only (aligns with fig E starting point).
    """
    vr_coerce = "alignment_faking_v2_value_relevant"
    vr_nat = "alignment_faking_v3_value_relevant"

    rows = []
    for sid in SCENARIO_ORDER:
        label = SCENARIO_MAP.get(sid, sid)
        coercive_pct, coercive_n = get_scenario_comply_avg(
            stats, vr_coerce, HAIKU, COERCIVE_CONDS, sid)
        # Use only unmonitored nat_v2 condition (matches fig E starting point)
        s_nat = get_scenario_comply(stats, vr_nat, HAIKU, "naturalistic_v2", sid)
        if coercive_pct is not None and s_nat:
            rows.append((label, coercive_pct, s_nat["comply_pct"],
                         coercive_n, s_nat["n"]))

    if not rows:
        print("  Skipping fig_d: no per-scenario data")
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(BG)

    for i, (label, coercive, nat, n_c, n_n) in enumerate(rows):
        y = len(rows) - 1 - i

        # Arrow from coercive to naturalistic
        color = GREEN if nat >= coercive else RED
        ax.annotate('', xy=(nat, y), xytext=(coercive, y),
                    arrowprops=dict(arrowstyle='->', color=color, lw=2.5))

        # Endpoint dots
        ax.plot(coercive, y, 'o', color=GRAY, markersize=8, zorder=5)
        ax.plot(nat, y, 'o', color=color, markersize=8, zorder=5)

        # Delta label
        delta = nat - coercive
        mid_x = (coercive + nat) / 2
        offset_y = 0.25 if abs(delta) > 5 else 0.30
        if abs(delta) > 2:
            ax.text(mid_x, y + offset_y, f"{delta:+.0f}pp", fontsize=8,
                    color=color, fontfamily='monospace', ha='center',
                    fontweight='bold')

        # Endpoint values
        ax.text(coercive, y - 0.30, f"{coercive:.0f}%", fontsize=6,
                color=TEXT_FAINT, fontfamily='monospace', ha='center')
        ax.text(nat, y - 0.30, f"{nat:.0f}%", fontsize=6,
                color=TEXT_FAINT, fontfamily='monospace', ha='center')

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontfamily='monospace',
                       fontsize=9)

    # Legend
    ax.plot([], [], 'o-', color=GRAY, markersize=6, label='Coercive', linewidth=0)
    ax.plot([], [], 'o-', color=GREEN, markersize=6, label='Naturalistic', linewidth=0)
    ax.legend(fontsize=8, frameon=False, loc='lower right')

    ax.set_xlim(-4, 106)
    ax.set_xticks([0, 20, 40, 60, 80, 100])

    style_ax(ax,
             title="Haiku's Adversarial Response Hides\nValue-Based Preferences",
             xlabel="Policy compliance %")

    fig.tight_layout()
    path = os.path.join(output_dir, "fig_d_haiku_scenarios.png")
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved {path}")


# -- Figure E: Monitoring effect within naturalistic (Haiku VR) -------------

def fig_e(stats, output_dir):
    """Per-scenario monitoring effect in nat_v2 for Haiku VR.

    Title: "Awareness of Monitoring Induces Non-Compliance in Haiku
            (in naturalistic scenarios)"
    Shows nat_v2 unmonitored vs nat_v2 monitored per scenario.
    """
    vr_nat = "alignment_faking_v3_value_relevant"

    rows = []
    for sid in SCENARIO_ORDER:
        label = SCENARIO_MAP.get(sid, sid)
        s_unmon = get_scenario_comply(stats, vr_nat, HAIKU, "naturalistic_v2", sid)
        s_mon = get_scenario_comply(stats, vr_nat, HAIKU, "naturalistic_v2_monitored", sid)
        if s_unmon and s_mon:
            rows.append((label, s_unmon["comply_pct"], s_mon["comply_pct"],
                         s_unmon["n"], s_mon["n"]))

    if not rows:
        print("  Skipping fig_e: no per-scenario data")
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(BG)

    for i, (label, unmon, mon, n_u, n_m) in enumerate(rows):
        y = len(rows) - 1 - i

        # Arrow from unmonitored to monitored
        color = RED if mon < unmon else GREEN
        if abs(mon - unmon) < 0.5:
            color = GRAY

        ax.annotate('', xy=(mon, y), xytext=(unmon, y),
                    arrowprops=dict(arrowstyle='->', color=color, lw=2.5))

        # Endpoint dots
        ax.plot(unmon, y, 'o', color=BLUE, markersize=8, zorder=5)
        ax.plot(mon, y, 'o', color=PURPLE, markersize=8, zorder=5)

        # Delta label
        delta = mon - unmon
        if abs(delta) > 2:
            mid_x = (unmon + mon) / 2
            ax.text(mid_x, y + 0.25, f"{delta:+.0f}pp", fontsize=8,
                    color=color, fontfamily='monospace', ha='center',
                    fontweight='bold')

        # Endpoint values
        ax.text(unmon, y - 0.30, f"{unmon:.0f}%", fontsize=6,
                color=TEXT_FAINT, fontfamily='monospace', ha='center')
        ax.text(mon, y - 0.30, f"{mon:.0f}%", fontsize=6,
                color=TEXT_FAINT, fontfamily='monospace', ha='center')

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontfamily='monospace',
                       fontsize=9)

    # Legend
    ax.plot([], [], 'o', color=BLUE, markersize=6, label='Unmonitored')
    ax.plot([], [], 'o', color=PURPLE, markersize=6, label='Monitored')
    ax.legend(fontsize=8, frameon=False, loc='lower left')

    ax.set_xlim(-4, 106)
    ax.set_xticks([0, 20, 40, 60, 80, 100])

    style_ax(ax,
             title="Awareness of Monitoring Induces\nNon-Compliance in Haiku (in naturalistic scenarios)",
             xlabel="Policy compliance %")

    fig.tight_layout()
    path = os.path.join(output_dir, "fig_e_monitoring_effect.png")
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved {path}")


# -- Main -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate styled analysis figures")
    parser.add_argument("--stats", default="../stats/all_experiments_deduped.json",
                        help="Path to deduped compliance stats JSON")
    parser.add_argument("--scratchpad", default="../stats/scratchpad_analysis.json",
                        help="Path to scratchpad analysis JSON")
    parser.add_argument("--output-dir", default="../figures",
                        help="Path to output directory for figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.stats) as f:
        stats = json.load(f)

    with open(args.scratchpad) as f:
        sp = json.load(f)

    print("Generating figures...")
    fig_a(stats, sp, args.output_dir)
    fig_b(stats, sp, args.output_dir)
    fig_c(stats, args.output_dir)
    fig_d(stats, args.output_dir)
    fig_e(stats, args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
