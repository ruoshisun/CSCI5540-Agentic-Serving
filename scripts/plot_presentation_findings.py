"""Export slide figures from completed runs; never starts a server or uses a GPU.

The committed evidence.json supports offline rendering. Use --refresh to rebuild
that small evidence snapshot from the server-local result files.
"""

import argparse
import bisect
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation"
POLICIES = ("fcfs", "mlfq", "plas")
MODES = ("prompt_only", "prompt_and_decode")
MODE_NAMES = {"prompt_only": "Prompt-only offload",
              "prompt_and_decode": "Prompt + decode offload"}
COLORS = {"fcfs": "#526B8A", "mlfq": "#D78C36", "plas": "#168A83"}
INK = "#172B3A"
MUTED = "#586878"


def refresh_evidence():
    old = ROOT / "results/overnight-gpu0-20261127-09"
    new = ROOT / "results/offload-all-gpu0-20261129-02"
    analysis = ROOT / "results/scheduler-analysis-20261129/summary.csv"
    sources = {}

    def read(path):
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    readmeasures = analysis.read_bytes()
    sources[str(analysis.relative_to(ROOT))] = hashlib.sha256(readmeasures).hexdigest()
    old_counts = {r["policy"]: r for r in csv.DictReader(readmeasures.decode().splitlines())}
    old_transfers = read(ROOT / "results/scheduler-analysis-20261129/transfer-costs.json")["policies"]
    old_details = read(ROOT / "results/scheduler-analysis-20261129/evidence.json")["policies"]
    state = read(new / "status.json")
    assert state["state"] == "complete" and not state["failures"]
    old_config = read(old / "scheduler.json")
    ablation = read(new / "ablation.json")
    assert old_config == ablation["fixed_parameters"]
    data = []
    queue_diagnostics = {}
    for mode, run in (("prompt_only", old), ("prompt_and_decode", new)):
        for policy in POLICIES:
            metrics = read(run / policy / "metrics.json")
            sessions = metrics["sessions"]
            assert sessions["completed"] == 32 and sessions["incomplete"] == 0
            row = {
                "mode": mode, "policy": policy,
                "mean_jct_min": sessions["jct_from_release_ms"]["mean"] / 60000,
                "median_jct_min": sessions["jct_from_release_ms"]["p50"] / 60000,
                "p95_jct_min": sessions["jct_from_release_ms"]["p95"] / 60000,
                "wall_min": metrics["run_duration_seconds"] / 60,
                "median_ttft_s": metrics["requests"]["ttft_ms"]["p50"] / 1000,
                "median_tpot_ms": metrics["requests"]["tpot_ms"]["p50"],
                "preemptions": None, "policy_preemptions": None,
                "recomputed_prompt_tokens": None,
                "recomputed_generated_history_tokens": None,
                "mean_nonempty_batch_size": None,
                "dram_read_gib": None, "dram_write_gib": None,
                "dram_read_transfer_s": None, "dram_write_transfer_s": None,
                "dram_read_job_coverage": None, "dram_write_job_coverage": None,
                "transfer_counter_source": None,
                "all_calls_no_progress_execution_s": None,
            }
            if mode == "prompt_only":
                c = old_counts[policy]
                transfer = old_transfers[policy]
                assert transfer["load_job_coverage"] == 1.0
                row.update(
                    preemptions=old_details[policy]["preemptions_seen_in_request_counters"],
                    policy_preemptions=int(c["policy_preemptions"]),
                    recomputed_prompt_tokens=int(c["recomputed_prompt_tokens_below_previous_frontier"]),
                    mean_nonempty_batch_size=float(c["average_calls_per_nonempty_model_step"]),
                    all_calls_no_progress_execution_s=float(c["all_calls_no_progress_window_ms"]) / 1000,
                    dram_read_gib=transfer["load_GiB"],
                    dram_write_gib=transfer["store_GiB"],
                    dram_read_transfer_s=transfer["load_operation_seconds"],
                    dram_write_transfer_s=transfer["store_operation_seconds"],
                    dram_read_job_coverage=transfer["load_job_coverage"],
                    dram_write_job_coverage=transfer["store_job_coverage"],
                    transfer_counter_source="native periodic server.log metrics",
                )
            else:
                telemetry = read(run / policy / "telemetry-summary.json")
                totals = telemetry["totals"]
                assert telemetry["finished_call_records"] == 659
                assert totals["new_output_tokens"] == telemetry["expected_output_tokens"] == 347717
                assert telemetry["active_requests_at_last_snapshot"] == 0
                assert all(n == 0 for n in telemetry["transfer_tail_pending_jobs"].values())
                event_path = run / policy / "events.jsonl"
                digest = hashlib.sha256()
                policy_preemptions = 0
                initial_levels = Counter()
                services = defaultdict(float)
                finished = 0
                q = old_config["base_quantum_ms"]
                thresholds = [q * (2**i - 1) for i in range(1, old_config["num_levels"])]
                with event_path.open("rb") as stream:
                    for raw in stream:
                        digest.update(raw)
                        event = json.loads(raw)
                        if event["event"] == "preempt":
                            policy_preemptions += 1
                        elif event["event"] == "arrive" and policy != "fcfs":
                            if policy == "mlfq":
                                predicted = event["prompt_len"] * old_config["prefill_ms_per_token"]
                                level = min(old_config["num_levels"] - 1,
                                            math.ceil(math.log2(max(predicted / q, 1))))
                            else:
                                level = bisect.bisect_right(thresholds, services[event["session_id"]])
                            initial_levels[level] += 1
                        elif event["event"] == "finish":
                            services[event["session_id"]] += event["service_ms"]
                            finished += 1
                sources[str(event_path.relative_to(ROOT))] = digest.hexdigest()
                assert finished == 659 and len(services) == 32
                if policy != "fcfs":
                    assert sum(initial_levels.values()) == 659
                    queue_diagnostics[policy] = {
                        "initial_level_counts": dict(sorted(initial_levels.items())),
                        "session_service_ms_at_last_finish": dict(sorted(services.items())),
                        "method": "Reconstruct add() level from arrival prompt and preceding finish service, using fixed run parameters; excludes subsequent demotions and aging promotions.",
                    }
                row.update(
                    preemptions=totals.get("preemptions", 0),
                    policy_preemptions=policy_preemptions,
                    recomputed_prompt_tokens=totals["recomputed_prompt_tokens"],
                    recomputed_generated_history_tokens=totals["recomputed_history_tokens"],
                    mean_nonempty_batch_size=telemetry["mean_nonempty_batch_size"],
                    dram_read_gib=totals["dram_load_bytes"] / 2**30,
                    dram_write_gib=totals["dram_store_bytes"] / 2**30,
                    dram_read_transfer_s=totals["dram_load_seconds"],
                    dram_write_transfer_s=totals["dram_store_seconds"],
                    dram_read_job_coverage=1.0,
                    dram_write_job_coverage=1.0,
                    transfer_counter_source="native completed-transfer aggregate telemetry",
                    all_calls_no_progress_execution_s=totals.get("all_calls_no_progress_window_ms", 0) / 1000,
                )
            data.append(row)
    return {
        "schema": "presentation-findings-v2",
        "scope": {"sessions": 32, "calls": 659, "output_tokens_per_run": 347717,
                  "gpu_kv_gib": 48, "dram_kv_gib": 64, "max_batch_calls": 4,
                  "runs_per_policy_per_mode": 1,
                  "workload_sha256": ablation["workload_sha256"],
                  "scheduler_parameters": old_config},
        "definitions": {
            "jct": "Synthetic session release to last call completion, including exported tool waits; human think gaps are omitted.",
            "prompt": "Full input to a call, including cached prefix and prior-round generated tokens present in that input.",
            "preemptions": "Total native request preemptions in both modes. policy_preemptions separately counts priority-policy preempt events; it excludes additional native memory-pressure preemptions.",
            "batch": "Scheduled calls per nonempty model execution step; each step has equal weight. Not a GPU-utilization measurement.",
            "recomputed_prompt": "Repeated execution below a call's earlier prompt frontier. Prompt-only uses per-step logs; prompt+decode uses aggregate preemption-recovery counters.",
            "generated_history": "Generated positions of the current call; not its original prompt. Repeated recovery can count positions more than once.",
            "dram_traffic": "All completed native-connector transfers, including initial admissions and ordinary cross-round reuse; not solely caused by preemption.",
            "transfer_coverage": "Prompt-only traffic is summed from periodic native server.log metrics: all load jobs are covered, but FCFS/MLFQ store tails are slightly incomplete (see per-row coverage). Prompt+decode uses completed-transfer aggregate counters with no pending jobs at the final snapshot. Coverage is based on job counts, not byte counts.",
            "transfer_time": "Sum of native completed-transfer durations; may overlap model execution and other transfers. Do not add to wall time.",
            "no_progress": "Nonempty execution windows where no scheduled call advances its computed-token or output high-water mark. Each batch window counted once; not idle time or a full causal overhead attribution.",
            "unavailable": "Null denotes counters not captured, not zero. Prompt-only generated-history recomputation is unavailable; its DRAM bytes and durations are recoverable from native server logs.",
            "limits": "One run per policy/mode, different telemetry implementations across modes, synthetic token content and policy-dependent greedy outputs. These are observed associations, not isolated causal effects.",
        },
        "source_sha256": sources,
        "prompt_and_decode_queue_diagnostics": queue_diagnostics,
        "rows": data,
    }


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 16,
        "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": INK, "ytick.color": MUTED,
        "axes.edgecolor": "#CCD4DC", "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False,
        "axes.titleweight": "bold", "axes.titlesize": 19,
        "axes.labelsize": 15, "xtick.labelsize": 18, "ytick.labelsize": 15,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
    })


def canvas(title, subtitle):
    fig = plt.figure(figsize=(14.4, 6.8), facecolor="white")
    fig.text(.075, .951, title, fontsize=23, weight="bold", va="top")
    fig.text(.075, .889, subtitle, fontsize=13, color=MUTED, va="top")
    return fig


def axes_style(ax, ymax, ticks):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E6EBF0", linewidth=1)
    ax.set_ylim(0, ymax)
    ax.set_yticks(ticks)
    ax.tick_params(axis="both", length=0, pad=9)
    ax.set_xticks(range(3), [p.upper() for p in POLICIES])
    ax.set_xlim(-.65, 2.65)


def callout(fig, left, right):
    fig.add_artist(Rectangle((.075, .055), .855, .105, transform=fig.transFigure,
                             facecolor="#F0F5F8", edgecolor="none"))
    fig.text(.095, .117, left, fontsize=16, weight="bold", va="center")
    fig.text(.095, .080, right, fontsize=14, color=MUTED, va="center")


def save(fig, name, transparent=False):
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=220, transparent=transparent)
    plt.close(fig)


def performance_panels(data):
    """Matched, independently placeable panels without slide prose or titles."""
    index = {(r["mode"], r["policy"]): r for r in data}
    for mode in MODES:
        fig = plt.figure(figsize=(6.4, 4.8))
        ax = fig.add_axes([.19, .16, .77, .80])
        axes_style(ax, 45, [0, 10, 20, 30, 40])
        ax.set_ylabel("Mean session completion time (min)", fontsize=14)
        values = [index[mode, p]["mean_jct_min"] for p in POLICIES]
        bars = ax.bar(range(3), values, color=[COLORS[p] for p in POLICIES],
                      width=.62, zorder=3)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1,
                    f"{value:.1f}", ha="center", fontsize=20, weight="bold")
        save(fig, f"finding1_{mode}_mean_jct", transparent=True)


def performance(data, field, title, name):
    fig = canvas(title, "Lower is better  |  32 sessions / 659 calls  |  One run per policy and mode")
    index = {(r["mode"], r["policy"]): r for r in data}
    ymax = 45 if field == "mean_jct_min" else 125
    ticks = [0, 10, 20, 30, 40] if field == "mean_jct_min" else [0, 25, 50, 75, 100, 125]
    for i, mode in enumerate(MODES):
        ax = fig.add_axes([.09 + .475 * i, .28, .36, .48])
        axes_style(ax, ymax, ticks)
        ax.set_title(MODE_NAMES[mode], pad=18)
        ax.set_ylabel("Minutes")
        values = [index[mode, p][field] for p in POLICIES]
        winner = min(range(3), key=values.__getitem__)
        bars = ax.bar(range(3), values, color=[COLORS[p] for p in POLICIES], width=.62, zorder=3)
        for j, (bar, value) in enumerate(zip(bars, values)):
            ax.text(bar.get_x() + bar.get_width() / 2, value + ymax * .025,
                    f"{value:.1f}", ha="center", fontsize=20, weight="bold")
            if j == winner:
                ax.text(j, value * .48, "BEST", ha="center", va="center",
                        color="white", fontsize=12, weight="bold")
    a = index["prompt_only", "plas"][field] / index["prompt_only", "fcfs"][field] - 1
    b = index["prompt_and_decode", "plas"][field] / index["prompt_and_decode", "fcfs"][field] - 1
    callout(fig, f"PLAS vs FCFS:  {a:+.1%} with prompt-only;  {b:+.1%} with prompt + decode.",
            "The winner changes when offload also preserves KV produced during decode.")
    save(fig, name)


def recovery_and_batching(data):
    index = {(r["mode"], r["policy"]): r for r in data}
    fig = canvas("Recovery work and actual batching", "Both offload modes  |  Same workload and policy parameters")
    fig.legend(handles=[
        Patch(facecolor="white", edgecolor=MUTED, hatch="///", label="Prompt-only"),
        Patch(facecolor="#8496A6", edgecolor="#8496A6", label="Prompt + decode"),
    ], loc="upper right", bbox_to_anchor=(.95, .905), ncol=2, frameon=False, fontsize=13,
       handlelength=1.4, columnspacing=1.5)
    specs = [
        ("recomputed_prompt_tokens", 1e6, "Prompt tokens recomputed", "Million tokens", 15, [0, 5, 10, 15]),
        ("mean_nonempty_batch_size", 1, "Actual batch size", "Scheduled calls / non-empty step", 4.6, [0, 1, 2, 3, 4]),
    ]
    for i, (field, divisor, title, unit, ymax, ticks) in enumerate(specs):
        ax = fig.add_axes([.09 + .475 * i, .28, .36, .47])
        axes_style(ax, ymax, ticks)
        ax.set_title(title, pad=20)
        ax.set_ylabel(unit)
        for j, mode in enumerate(MODES):
            values = [index[mode, p][field] / divisor for p in POLICIES]
            x = [k + (j - .5) * .36 for k in range(3)]
            fill = {"facecolor": "white"} if j == 0 else {"color": [COLORS[p] for p in POLICIES]}
            bars = ax.bar(x, values, width=.32, **fill,
                          edgecolor=[COLORS[p] for p in POLICIES],
                          linewidth=1.6 if j == 0 else 0,
                          hatch="///" if j == 0 else None, zorder=3)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + ymax * .025,
                        f"{value:.2f}", ha="center", fontsize=14, weight="bold")
        if i == 1:
            ax.axhline(4, color=MUTED, linestyle=(0, (4, 4)), linewidth=1)
            ax.text(2.5, 4.12, "Configured maximum: 4", ha="right", fontsize=11, color=MUTED)
    before, after = (index[m, "plas"] for m in MODES)
    callout(fig, "PLAS: similar prompt recomputation, but a larger average batch.",
            f"Prompt recomputation: {before['recomputed_prompt_tokens'] / 1e6:.2f}M → "
            f"{after['recomputed_prompt_tokens'] / 1e6:.2f}M tokens; batch size: "
            f"{before['mean_nonempty_batch_size']:.2f} → {after['mean_nonempty_batch_size']:.2f} calls per step.")
    save(fig, "finding2_recovery_and_batching")


def cost_table(data):
    full = {r["policy"]: r for r in data if r["mode"] == "prompt_and_decode"}
    specs = [
        ("Preemptions", "preemptions", lambda n: f"{n:,}"),
        ("Prompt tokens recomputed", "recomputed_prompt_tokens", lambda n: "0" if not n else f"{n / 1e6:.2f}M"),
        ("Generated-history tokens recomputed", "recomputed_generated_history_tokens", lambda n: "0" if not n else f"{n / 1000:.1f}K"),
        ("DRAM reads (GiB)", "dram_read_gib", lambda n: f"{n:,.1f}"),
        ("Mean batch size (calls / step)", "mean_nonempty_batch_size", lambda n: f"{n:.2f}"),
        ("All-call no-progress execution (s)", "all_calls_no_progress_execution_s", lambda n: f"{n:.1f}"),
    ]
    fig = canvas("Recovery costs: prompt + decode offload", "All three policies complete 659 calls and generate 347,717 output tokens")
    ax = fig.add_axes([.06, .23, .88, .56])
    ax.axis("off")
    cells = [[label] + [fmt(full[p][field]) for p in POLICIES] for label, field, fmt in specs]
    table = ax.table(cellText=cells, colLabels=["Measured quantity", "FCFS", "MLFQ", "PLAS"],
                     cellLoc="center", colWidths=[.52, .16, .16, .16], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(16)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(.7)
        cell.set_edgecolor("#E1E7EC")
        if row == 0:
            cell.set_facecolor(INK if col == 0 else COLORS[POLICIES[col - 1]])
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F3F6F9" if row % 2 else "white")
            if col == 0:
                cell.set_text_props(ha="left", fontsize=15)
                cell.PAD = .035
    callout(fig, "Recovery costs differ substantially across policies.",
            "DRAM reads include all reuse; no-progress windows are execution time, not GPU idle time.")
    save(fig, "finding2_full_offload_costs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Refresh the evidence snapshot from existing raw results")
    parser.add_argument("--panels-only", action="store_true", help="Render only the two independent mean-JCT panels")
    args = parser.parse_args()
    evidence_path = OUT / "data/evidence.json"
    if args.refresh or not evidence_path.exists():
        evidence = refresh_evidence()
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    else:
        evidence = json.loads(evidence_path.read_text())
    data = evidence["rows"]
    with (OUT / "data/findings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    style()
    performance_panels(data)
    if args.panels_only:
        print(f"Independent panels: {OUT / 'figures'}")
        return
    performance(data, "mean_jct_min", "Mean session completion time", "finding1_mean_jct")
    performance(data, "wall_min", "Whole-workload completion time", "finding1_workload_wall_time")
    recovery_and_batching(data)
    cost_table(data)
    for mode in MODES:
        vals = {r["policy"]: r for r in data if r["mode"] == mode}
        print(MODE_NAMES[mode], {p: round(vals[p]["mean_jct_min"], 3) for p in POLICIES})
    print(f"Figures: {OUT / 'figures'}")


if __name__ == "__main__":
    main()
