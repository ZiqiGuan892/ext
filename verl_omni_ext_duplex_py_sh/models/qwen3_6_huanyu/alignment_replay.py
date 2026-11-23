"""Diagnostic token replay AFTER raw logprobs, outside the model graph.

Never used in ordinary training. An explicit per-request token list forces the
same response prefix in paired comparisons. vLLM V1 computes raw logprobs
before this processor; those probabilities remain the quantities under test.
"""

from vllm.v1.sample.logits_processor.interface import LogitsProcessor, MoveDirectionality


KEY = "huanyu_alignment_replay_tokens"


class AlignmentReplayProcessor(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        if vllm_config.model_config.logprobs_mode != "raw_logprobs":
            raise ValueError("Alignment replay requires genuine raw_logprobs")
        if vllm_config.speculative_config is not None:
            raise ValueError("Alignment replay does not support speculative decoding")
        self.requests = {}

    @classmethod
    def validate_params(cls, sampling_params):
        tokens = (sampling_params.extra_args or {}).get(KEY)
        if tokens is not None and (not isinstance(tokens, list) or not tokens
                                  or any(type(t) is not int or t < 0 for t in tokens)):
            raise ValueError("Replay tokens must be a nonempty list of nonnegative integer IDs")

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        if batch_update is None:
            return
        for index in batch_update.removed:
            self.requests.pop(index, None)
        for index, params, _, output_tokens in batch_update.added:
            self.validate_params(params)
            tokens = (params.extra_args or {}).get(KEY)
            if tokens is None:
                self.requests.pop(index, None)
            else:
                self.requests[index] = (tuple(tokens), output_tokens)
        for source, destination, direction in batch_update.moved:
            a, b = self.requests.get(source), self.requests.get(destination)
            self._set(destination, a)
            self._set(source, b if direction == MoveDirectionality.SWAP else None)

    def _set(self, index, value):
        if value is None:
            self.requests.pop(index, None)
        else:
            self.requests[index] = value

    def apply(self, logits):
        for index, (tokens, history) in self.requests.items():
            position = len(history)
            if index >= logits.shape[0] or position >= len(tokens):
                raise RuntimeError("Replay request position is outside the scheduled batch/trajectory")
            token = tokens[position]
            if token >= logits.shape[-1]:
                raise ValueError("Replay token is outside the model vocabulary")
            logits[index].fill_(-float("inf"))
            logits[index, token] = 0
        return logits
