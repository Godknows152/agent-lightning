"""Compare completed fog training steps only; no GPU or tracking API needed."""

import argparse
import re
from pathlib import Path
from statistics import mean

STEP = re.compile(r"\bstep:(\d+) - ")
FIELD = re.compile(r"([\w/@.-]+):(?:np.float\d+\()?([-+\d.eE]+)(?=\)?(?:\s|$))")
BRANCH = "actor/decision_branch_entropy_"
VAL = "val-aux/restoration/reward/mean@3"


def load(path: Path) -> dict[int, dict[str, float]]:
    rows = {}
    with path.open(errors="replace") as stream:
        for line in stream:
            match = STEP.search(line)
            if not match or "timing_s/step:" not in line or not line.endswith("\n"):
                continue
            step = int(match[1])
            if step in rows:
                raise ValueError(f"{path}: duplicate step {step}; supply one run per file")
            rows[step] = {k: float(v) for k, v in FIELD.findall(line)}
    return rows


def summarize(rows: list[dict[str, float]]) -> str:
    def avg(key: str) -> float:
        return mean(row[key] for row in rows)

    turns = sum(row[BRANCH + 'total_turns'] for row in rows)
    if turns <= 0:
        raise ValueError("No recorded decision turns")

    def pct(key: str) -> float:
        return 100 * sum(row[key] for row in rows) / turns

    xml_key = BRANCH + 'xml_fallback_turns'
    xml = f'{pct(xml_key):7.2f}' if all(xml_key in row for row in rows) else '    N/A'
    return (
        f"{avg('critic/rewards/mean'):7.3f} {avg('restoration_reward/pure_image_reward_mean'):7.3f} "
        f"{avg('restoration_reward/other_penalty_mean'):7.3f} "
        f"{pct('restoration_penalty/invalid_restoration_action_count'):7.2f} "
        f"{mean(row.get('restoration_penalty/generated_response_length_limit_reached_count', 0) for row in rows):7.2f} "
        f"{pct(BRANCH + 'written_turns'):7.2f} {xml} "
        f"{avg('actor/tool_choice_entropy'):7.3f} {avg('actor/action_path_entropy'):7.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    runs = [load(path) for path in parser.parse_args().logs]
    common = set.intersection(*(set(run) for run in runs))
    if 1 not in common:
        parser.error('No common completed step 1 yet')
    print('run step    reward   image penalty bad/100 cut/step  write%    xml%    tool    path')
    for start, end in [(1, 1), (1, 5), (1, 10), (11, 20), (21, 28), (29, 32), (33, 36), (37, 40), (41, 50)]:
        ids = range(start, end + 1)
        if common.issuperset(ids):
            for i, run in enumerate(runs, 1):
                print(f'{i:3} {start:2}-{end:<2} {summarize([run[j] for j in ids])}')
    for step in sorted(common):
        if all(VAL in run[step] for run in runs):
            print(f'validation@{step}:', *(round(run[step][VAL], 4) for run in runs))


if __name__ == '__main__':
    main()
