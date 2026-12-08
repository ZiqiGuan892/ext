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
