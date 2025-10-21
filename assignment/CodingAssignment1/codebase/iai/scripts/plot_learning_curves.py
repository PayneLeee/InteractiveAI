import argparse
import os
import re
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def find_event_file(run_dir: str) -> str:
    """Return the first TensorBoard event file path in the given run directory.

    Assumes there is exactly one event file per run directory created by run_hw1.py.
    """
    for fname in os.listdir(run_dir):
        if fname.startswith("events.out.tfevents"):
            return os.path.join(run_dir, fname)
    return ""


def load_scalar_series(event_file: str, tag: str) -> List[Tuple[int, float]]:
    """Load a scalar time series (step, value) from a TensorBoard event file.

    Returns a list of (step, value) tuples ordered by step.
    """
    if not os.path.isfile(event_file):
        return []

    # Create accumulator; avoid version-specific size_guidance constants for compatibility
    acc = EventAccumulator(event_file)
    acc.Reload()

    if tag not in acc.Tags().get("scalars", []):
        return []

    events = acc.Scalars(tag)
    return [(e.step, float(e.value)) for e in events]


def discover_runs(data_dir: str, run_prefix: str) -> Dict[str, List[str]]:
    """Discover run directories under data_dir matching the given prefix and group by env.

    Returns a dict env_name -> list[run_dir]. For example:
    {
        'Ant-v4': ['data/q2_dagger_ant_Ant-v4_20-10-2025_16-08-23', ...],
        'Walker2d-v4': [...]
    }
    """
    env_to_runs: Dict[str, List[str]] = {}
    if not os.path.isdir(data_dir):
        return env_to_runs

    for entry in os.listdir(data_dir):
        # Expect names like q2_dagger_ant_Ant-v4_20-10-2025_16-08-23
        if not entry.startswith(run_prefix):
            continue
        env_match = re.search(r"_(Ant-v4|Walker2d-v4|HalfCheetah-v4|Hopper-v4)_", entry)
        if not env_match:
            continue
        env_name = env_match.group(1)
        run_dir = os.path.join(data_dir, entry)
        if not os.path.isdir(run_dir):
            continue
        env_to_runs.setdefault(env_name, []).append(run_dir)

    return env_to_runs


def plot_learning_curves(
    data_dir: str,
    run_prefix: str,
    mean_tag: str,
    std_tag: str,
    output_dir: str,
) -> None:
    """Create per-environment learning curves with error bars and save figures.

    For each environment, we aggregate all runs found under data_dir with the given
    run_prefix. If multiple runs per env exist, we will plot each as a faint line
    and also plot the average across runs when steps align.
    """
    os.makedirs(output_dir, exist_ok=True)
    env_to_runs = discover_runs(data_dir, run_prefix)

    if not env_to_runs:
        print(f"No runs found under '{data_dir}' with prefix '{run_prefix}'.")
        return

    for env_name, run_dirs in env_to_runs.items():
        plt.figure(figsize=(8, 5))
        plt.title(f"{run_prefix} learning curve — {env_name}")
        plt.xlabel("Iteration")
        plt.ylabel("Eval_AverageReturn")

        # Collect all runs' series
        series_list: List[List[Tuple[int, float]]] = []
        std_series_list: List[List[Tuple[int, float]]] = []

        for run_dir in sorted(run_dirs):
            event_file = find_event_file(run_dir)
            if not event_file:
                continue
            mean_series = load_scalar_series(event_file, mean_tag)
            std_series = load_scalar_series(event_file, std_tag)
            if mean_series:
                series_list.append(mean_series)
            if std_series:
                std_series_list.append(std_series)

            # Plot individual run as a faint line (no error bars for per-run to keep it clean)
            if mean_series:
                steps, values = zip(*mean_series)
                plt.plot(steps, values, color="#1f77b4", alpha=0.25, linewidth=1)

        # If we have at least one run, compute and plot the per-step average and error bars
        if series_list:
            # Align by step key: DAgger uses step==iteration index
            # Build map: step -> list of values
            step_to_vals: Dict[int, List[float]] = {}
            for series in series_list:
                for step, val in series:
                    step_to_vals.setdefault(step, []).append(val)

            steps_sorted = sorted(step_to_vals.keys())
            mean_vals = [sum(step_to_vals[s]) / len(step_to_vals[s]) for s in steps_sorted]

            # If std_tag present, prefer using it from the first matching run to draw error bars.
            # Otherwise compute empirical std over available runs at each step.
            if std_series_list:
                # Use the first std_series assuming steps match scalar logging
                ref_std = {step: val for step, val in std_series_list[0]}
                yerr = [ref_std.get(s, 0.0) for s in steps_sorted]
            else:
                import math
                yerr = []
                for s in steps_sorted:
                    vals = step_to_vals[s]
                    if len(vals) <= 1:
                        yerr.append(0.0)
                    else:
                        mu = sum(vals) / len(vals)
                        var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
                        yerr.append(math.sqrt(var))

            plt.errorbar(
                steps_sorted,
                mean_vals,
                yerr=yerr,
                color="#1f77b4",
                linewidth=2,
                elinewidth=1,
                capsize=3,
                label="Mean ± Std",
            )

        plt.legend()
        plt.grid(True, alpha=0.3)

        out_path = os.path.join(output_dir, f"{run_prefix}_{env_name}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved: {out_path}")


def plot_combined_learning_curves(
    data_dir: str,
    run_prefix: str,
    mean_tag: str,
    std_tag: str,
    output_path: str,
) -> None:
    """Create a single 2x2 multi-panel figure for all environments and save it.

    Panels are ordered: Ant-v4, Walker2d-v4, HalfCheetah-v4, Hopper-v4 (if present).
    """
    env_order = ["Ant-v4", "Walker2d-v4", "HalfCheetah-v4", "Hopper-v4"]
    env_to_runs = discover_runs(data_dir, run_prefix)
    if not env_to_runs:
        print(f"No runs found under '{data_dir}' with prefix '{run_prefix}'.")
        return

    import math
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=False)
    axes = axes.flatten()

    for idx, env_name in enumerate(env_order):
        ax = axes[idx]
        ax.set_title(env_name)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Eval_AverageReturn")

        run_dirs = env_to_runs.get(env_name, [])
        if not run_dirs:
            ax.text(0.5, 0.5, "No runs", ha='center', va='center', transform=ax.transAxes)
            ax.grid(True, alpha=0.3)
            continue

        series_list: List[List[Tuple[int, float]]] = []
        std_series_list: List[List[Tuple[int, float]]] = []
        for run_dir in sorted(run_dirs):
            event_file = find_event_file(run_dir)
            if not event_file:
                continue
            mean_series = load_scalar_series(event_file, mean_tag)
            std_series = load_scalar_series(event_file, std_tag)
            if mean_series:
                series_list.append(mean_series)
                steps, values = zip(*mean_series)
                ax.plot(steps, values, color="#1f77b4", alpha=0.25, linewidth=1)
            if std_series:
                std_series_list.append(std_series)

        if series_list:
            step_to_vals: Dict[int, List[float]] = {}
            for series in series_list:
                for step, val in series:
                    step_to_vals.setdefault(step, []).append(val)
            steps_sorted = sorted(step_to_vals.keys())
            mean_vals = [sum(step_to_vals[s]) / len(step_to_vals[s]) for s in steps_sorted]

            if std_series_list:
                ref_std = {step: val for step, val in std_series_list[0]}
                yerr = [ref_std.get(s, 0.0) for s in steps_sorted]
            else:
                yerr = []
                for s in steps_sorted:
                    vals = step_to_vals[s]
                    if len(vals) <= 1:
                        yerr.append(0.0)
                    else:
                        mu = sum(vals) / len(vals)
                        var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
                        yerr.append(math.sqrt(var))

            ax.errorbar(
                steps_sorted,
                mean_vals,
                yerr=yerr,
                color="#1f77b4",
                linewidth=2,
                elinewidth=1,
                capsize=3,
                label="Mean ± Std",
            )

        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved combined figure: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot learning curves from TensorBoard event files.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../data"),
        help="Directory containing run subdirectories (default: ../../data relative to this script)",
    )
    parser.add_argument(
        "--run_prefix",
        type=str,
        default="q2_dagger_",
        help="Prefix of run directories to include (e.g., q2_dagger_)",
    )
    parser.add_argument(
        "--mean_tag",
        type=str,
        default="Eval_AverageReturn",
        help="TensorBoard scalar tag for mean (default: Eval_AverageReturn)",
    )
    parser.add_argument(
        "--std_tag",
        type=str,
        default="Eval_StdReturn",
        help="TensorBoard scalar tag for std (default: Eval_StdReturn)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../data/plots"),
        help="Directory to save plots (default: ../../data/plots)",
    )
    parser.add_argument(
        "--combined_output",
        type=str,
        default="",
        help="If set, also save a single combined 2x2 figure to this path",
    )

    args = parser.parse_args()

    plot_learning_curves(
        data_dir=args.data_dir,
        run_prefix=args.run_prefix,
        mean_tag=args.mean_tag,
        std_tag=args.std_tag,
        output_dir=args.output_dir,
    )

    if args.combined_output:
        plot_combined_learning_curves(
            data_dir=args.data_dir,
            run_prefix=args.run_prefix,
            mean_tag=args.mean_tag,
            std_tag=args.std_tag,
            output_path=args.combined_output,
        )


if __name__ == "__main__":
    main()


