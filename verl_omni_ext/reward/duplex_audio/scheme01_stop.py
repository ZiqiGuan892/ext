"""Single target event: end the response on turn_eos, not silent wall time."""
import math

WINDOW_CONTRACT = 'target_event_turn_eos_u2o_state_v4'
EOS_STOP_REASONS = frozenset({'turn_eos', 'turn_eos_then_listen'})


class TurnStopController:
    """Observe all target input, then finish an explicitly ended AI turn.

    For u2o, remember window EOS across listen units. Any later speaking unit invalidates
    that end state. Prefix EOS and silence alone never establish completion.
    """

    def __init__(self, last_user_end_ms, prefix_units, tail_limit_ms=60000, *, allow_ended_before_input=False):
        if not math.isfinite(last_user_end_ms) or last_user_end_ms < 0:
            raise ValueError('Invalid target input endpoint')
        if type(prefix_units) is not int or prefix_units < 1:
            raise ValueError('Expected a nonempty causal prefix')
        if not math.isfinite(tail_limit_ms) or tail_limit_ms <= 0:
            raise ValueError('Invalid technical tail budget')
        if type(allow_ended_before_input) is not bool:
            raise ValueError('Expected an explicit observation policy')
        self.allow_ended_before_input = allow_ended_before_input
        self.last_user_end_ms = last_user_end_ms
        self.prefix_units = prefix_units
        self.tail_limit_ms = tail_limit_ms
        self.stopped = None
        self.ended_at_unit = None

    def update(self, unit_index, decision_ms, turn_eos, kind):
        if self.stopped is not None:
            raise ValueError('Cannot advance after stop')
        if type(turn_eos) is not bool:
            raise ValueError('Expected native boolean turn_eos')
        if kind not in {'listen', 'speak_done'}:
            raise ValueError('Expected a native completed-unit kind')
        if unit_index < self.prefix_units:
            return None
        if turn_eos:
            self.ended_at_unit = unit_index
        elif kind != 'listen':
            self.ended_at_unit = None
        if decision_ms < self.last_user_end_ms:
            return None
        if turn_eos:
            self.stopped = 'turn_eos'
        elif self.allow_ended_before_input and self.ended_at_unit is not None and kind == 'listen':
            self.stopped = 'turn_eos_then_listen'
        elif decision_ms - self.last_user_end_ms >= self.tail_limit_ms:
            self.stopped = 'tail_limit'
        return self.stopped
