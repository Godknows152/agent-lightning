import pytest

from verl.trainer.ppo.branch_schedule import BranchEntropySchedule


def test_schedule_boundaries_and_resume():
    schedule = BranchEntropySchedule(0.0005, 0.05, 0.15, 0.35, 0.65)
    for step, relative in [(5, 0), (10, 0.5), (15, 1), (35, 1), (50, 0.5), (65, 0), (100, 0)]:
        assert schedule.at(step, 100)[0] == pytest.approx(relative * schedule.max_coeff)
    steps = [schedule.at(i, 248) for i in range(1, 249)]
    assert [sum(phase == k for _, phase in steps) for k in range(5)] == [12, 25, 49, 75, 87]
    resumed = BranchEntropySchedule(**vars(schedule))
    assert [resumed.at(i, 248) for i in range(91, 249)] == steps[90:]
    with pytest.raises(ValueError):
        schedule.at(1, 0)


@pytest.mark.parametrize("peak,end", [(float("nan"), 0.65), (0, 0.65), (0.0005, 0.35), (0.0005, 1.1)])
def test_invalid_schedule(peak, end):
    with pytest.raises(ValueError):
        BranchEntropySchedule(peak, 0.05, 0.15, 0.35, end)
