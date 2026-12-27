# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the navigator against its teacher and against Metatron itself.

    python scripts/eval_navigator.py --checkpoint results/g1_navigator/last.ckpt

Every policy gets the same seeded trials on boxes never seen in training.

    metatron        raw goals, boxes hidden: the baseline
    metatron_boxes  raw goals, boxes shown: do Metatron's box inputs do anything?
    teacher         planner + controller + Metatron: the ceiling
    student         the trained navigator
    student_blind   the same with the boxes hidden: must be clearly worse

Results go to OUTPUT/<set>/<policy>/ (trials_*.csv, worst.png) and a table is
printed. "Touched" means a body origin came within 0.1 m of a box: a proxy, not
a measured contact force.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.inference.metatron_navigator_report import (  # noqa: E402
    add_run_arguments,
    badness,
    load_trials,
    plot_run,
    print_table,
    run_trials,
    summarize,
)

POLICIES = ("metatron", "metatron_boxes", "teacher", "student", "student_blind")
SETS = ("mixed", "headon", "recovery")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_run_arguments(parser)
    parser.add_argument("--checkpoint", help="The trained navigator (for student*).")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--sets", nargs="+", choices=SETS, default=["mixed", "headon"])
    parser.add_argument("--trials", type=int, default=500)
    args = parser.parse_args()
    if any(p.startswith("student") for p in args.policies) and not args.checkpoint:
        parser.error("student policies need --checkpoint")

    results = {}
    for trial_set in args.sets:
        table = {}
        for policy in args.policies:
            checkpoint = args.checkpoint if policy.startswith("student") else args.metatron
            folder = run_trials(args, policy, trial_set, args.trials, checkpoint)
            rows = load_trials(folder)
            table[policy] = summarize(rows)
            plot_run(folder, sorted(rows, key=badness), "worst",
                     f"{policy}, {trial_set}: worst trials", 20)
        print(f"\n=== {trial_set}")
        print_table(table)
        results[trial_set] = table
        if {"student", "teacher"} <= table.keys():
            student, teacher = table["student"], table["teacher"]
            gap = 100 * (teacher["success"] - student["success"])
            print(f"\nTarget: success within 5 points of the teacher: {gap:+.1f} points behind")
            print(f"Target: at most 5% of trials touch a box: {100 * student['touched']:.1f}%")
        if {"student", "student_blind"} <= table.keys():
            extra = table["student_blind"]["touched"] - table["student"]["touched"]
            print(f"Uses the boxes: hiding them adds {100 * extra:.1f} points of touched trials")
    path = Path(args.output) / "summary.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
