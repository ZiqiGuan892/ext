"""The only task-specific scoring boundary used by the continuous trainer."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RewardInput:
    sample_id: str
    member: int
    group_size: int
    policy_version: int
    gt: dict
    events: list[dict]
    actions: list[dict]
    context: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RewardOutput:
    reward: float
    diagnostics: dict = field(default_factory=dict)


def mock_group_reward(sample: RewardInput) -> RewardOutput:
    """Engineering fixture, NOT an assessment of generated behavior/quality."""
    if sample.group_size < 2 or sample.group_size % 2 or not 0 <= sample.member < sample.group_size:
        raise ValueError('[Reward] This mock fixture requires an even group and valid member')
    return RewardOutput(float(sample.member < sample.group_size // 2),
                        {'mock': True, 'used_for_training': 'mock_group_index'})
