
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

POLICIES = [
    "FastOnly",
    "NeuralOnly",
    "ConfidenceOnly",
    "EdgeShift",
]

SCENARIO_ORDER = [
    "light",
    "moderate",
    "heavy",
    "tight",
    "relaxed",
    "bursty",
]

METRICS = {
    "tcr": ("Timely-correct rate (%)", "tcr_comparison.png", 100),
    "accepted_accuracy": (
        "Accepted accuracy (%)", "accuracy_comparison.png", 100
    ),
    "no_result_rate": (
        "No-result rate (%)", "no_result_comparison.png", 100
    ),
    "operations_executed": (
        "Executed operations per 100 requests",
        "operations_comparison.png",
        1,
    ),
}


def read_csv(filename):
    with (RESULTS / filename).open(newline="") as file:
        return list(csv.DictReader(file))


def summary(values):
    values = list(values)

    if not values:
        raise ValueError("Cannot summarize empty data")

    return (
        statistics.mean(values),
        statistics.stdev(values) if len(values) > 1 else 0.0,
        len(values),
    )


def write_csv(filename, fieldnames, rows):
    with (RESULTS / filename).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


baseline = read_csv("experiment_results.csv")
threshold_rows = read_csv("threshold_sensitivity.csv")
latency_rows = read_csv("latency_sensitivity.csv")

scenarios = [
    scenario for scenario in SCENARIO_ORDER
    if any(row["scenario"] == scenario for row in baseline)
]

# Index baseline data by scenario, policy, and seed.
baseline_index = {}

for row in baseline:
    key = (row["scenario"], row["policy"], row["seed"])
    if key in baseline_index:
        raise ValueError(f"Duplicate baseline row: {key}")
    baseline_index[key] = row

baseline_groups = defaultdict(list)

for row in baseline:
    baseline_groups[(row["scenario"], row["policy"])].append(row)

statistical_rows = []


# --------------------------------------------------
# 1. Baseline figures and statistical summaries
# --------------------------------------------------

for metric, (ylabel, filename, scale) in METRICS.items():
    fig, ax = plt.subplots(figsize=(12, 5.5))

    x = list(range(len(scenarios)))
    width = 0.19

    for policy_index, policy in enumerate(POLICIES):
        means = []
        errors = []

        for scenario in scenarios:
            rows = baseline_groups[(scenario, policy)]

            values = [
                float(row[metric]) * scale
                for row in rows
            ]

            avg, sd, n = summary(values)

            means.append(avg)
            errors.append(sd)

            statistical_rows.append({
                "analysis": "baseline",
                "scenario": scenario,
                "policy": policy,
                "parameter": "default",
                "metric": metric,
                "n": n,
                "mean": avg,
                "std_dev": sd,
            })

        offsets = [
            position + (policy_index - 1.5) * width
            for position in x
        ]

        ax.bar(
            offsets,
            means,
            width,
            label=policy,
            yerr=errors,
            capsize=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([name.title() for name in scenarios])
    ax.set_xlabel("Workload scenario")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} — mean ± 1 SD")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9)

    if metric in ("tcr", "accepted_accuracy", "no_result_rate"):
        ax.set_ylim(0, 105)

    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=250)
    plt.close(fig)


# --------------------------------------------------
# 2. Confidence-threshold sensitivity
# --------------------------------------------------

threshold_groups = defaultdict(list)

for row in threshold_rows:
    key = (row["scenario"], float(row["threshold"]))
    threshold_groups[key].append(row)

fig, ax = plt.subplots(figsize=(10, 6))

threshold_scenarios = [
    name for name in SCENARIO_ORDER
    if any(row["scenario"] == name for row in threshold_rows)
]

for scenario in threshold_scenarios:
    thresholds = sorted(
        t for (name, t) in threshold_groups
        if name == scenario
    )

    means = []
    errors = []

    for threshold in thresholds:
        rows = threshold_groups[(scenario, threshold)]
        values = [float(row["tcr"]) * 100 for row in rows]

        avg, sd, n = summary(values)
        means.append(avg)
        errors.append(sd)

        statistical_rows.append({
            "analysis": "threshold",
            "scenario": scenario,
            "policy": "EdgeShift",
            "parameter": str(threshold),
            "metric": "tcr",
            "n": n,
            "mean": avg,
            "std_dev": sd,
        })

    ax.errorbar(
        thresholds,
        means,
        yerr=errors,
        marker="o",
        capsize=3,
        label=scenario.title(),
    )

ax.set_xlabel("Confidence threshold")
ax.set_ylabel("Timely-correct rate (%)")
ax.set_title("Confidence-threshold sensitivity — mean ± 1 SD")
ax.set_ylim(0, 105)
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES / "threshold_sensitivity.png", dpi=250)
plt.close(fig)


# --------------------------------------------------
# 3. Neural latency-estimate sensitivity
# --------------------------------------------------

latency_groups = defaultdict(list)

for row in latency_rows:
    key = (
        row["scenario"],
        row["policy"],
        int(row["estimated_neural_us"]),
    )
    latency_groups[key].append(row)

latency_scenarios = [
    name for name in SCENARIO_ORDER
    if any(row["scenario"] == name for row in latency_rows)
]

fig, ax = plt.subplots(figsize=(10, 6))

for scenario in latency_scenarios:
    estimates = sorted(
        estimate
        for (name, policy, estimate) in latency_groups
        if name == scenario and policy == "EdgeShift"
    )

    means = []
    errors = []

    for estimate in estimates:
        rows = latency_groups[
            (scenario, "EdgeShift", estimate)
        ]

        values = [float(row["tcr"]) * 100 for row in rows]
        avg, sd, n = summary(values)

        means.append(avg)
        errors.append(sd)

    ax.errorbar(
        [estimate / 1000 for estimate in estimates],
        means,
        yerr=errors,
        marker="o",
        capsize=3,
        label=scenario.title(),
    )

ax.set_xlabel("Estimated neural execution time (ms)")
ax.set_ylabel("Timely-correct rate (%)")
ax.set_title("Latency-estimate sensitivity — mean ± 1 SD")
ax.set_ylim(0, 105)
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()
fig.savefig(FIGURES / "latency_sensitivity.png", dpi=250)
plt.close(fig)

# Summarize all policies, not only those plotted.
for (scenario, policy, estimate), rows in sorted(
    latency_groups.items()
):
    for metric in METRICS:
        scale = METRICS[metric][2]
        values = [float(row[metric]) * scale for row in rows]
        avg, sd, n = summary(values)

        statistical_rows.append({
            "analysis": "latency",
            "scenario": scenario,
            "policy": policy,
            "parameter": str(estimate),
            "metric": metric,
            "n": n,
            "mean": avg,
            "std_dev": sd,
        })


# --------------------------------------------------
# 4. Paired EdgeShift versus baseline comparison
# --------------------------------------------------

paired_rows = []

for scenario in scenarios:
    for baseline_policy in POLICIES:
        if baseline_policy == "EdgeShift":
            continue

        for metric in METRICS:
            scale = METRICS[metric][2]
            differences = []

            seeds = sorted({
                seed for (name, policy, seed) in baseline_index
                if name == scenario and policy == "EdgeShift"
            })

            for seed in seeds:
                edge = baseline_index[
                    (scenario, "EdgeShift", seed)
                ]
                other = baseline_index[
                    (scenario, baseline_policy, seed)
                ]

                difference = (
                    float(edge[metric]) - float(other[metric])
                ) * scale

                differences.append(difference)

            avg, sd, n = summary(differences)

            paired_rows.append({
                "scenario": scenario,
                "comparison": f"EdgeShift - {baseline_policy}",
                "metric": metric,
                "n": n,
                "mean_difference": avg,
                "std_dev_difference": sd,
            })


# --------------------------------------------------
# 5. Save final numerical summaries
# --------------------------------------------------

write_csv(
    "statistical_summary.csv",
    [
        "analysis", "scenario", "policy", "parameter",
        "metric", "n", "mean", "std_dev",
    ],
    statistical_rows,
)

write_csv(
    "paired_comparisons.csv",
    [
        "scenario", "comparison", "metric", "n",
        "mean_difference", "std_dev_difference",
    ],
    paired_rows,
)

print(f"Analyzed {len(baseline)} baseline runs.")
print(f"Analyzed {len(threshold_rows)} threshold runs.")
print(f"Analyzed {len(latency_rows)} latency runs.")
print(f"Baseline scenarios: {', '.join(scenarios)}")
print("Saved six figures to results/figures/")
print("Saved results/statistical_summary.csv")
print("Saved results/paired_comparisons.csv")
