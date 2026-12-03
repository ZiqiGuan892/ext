"""Deterministic local score for the single-episode Pearson smoke."""

from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase


def compute_score(data_source=None, solution_str=None, ground_truth=None, **kwargs):
    return 0.0


class PrefillSmokeRewardManager(RewardManagerBase):
    """Score the metadata-only DataProto sent by the duplex AgentLoop."""

    def __init__(self, config, tokenizer, compute_score, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)

    async def run_single(self, data):
        score = self.compute_score()
        return {"reward_score": score, "reward_extra_info": {"acc": score}}
