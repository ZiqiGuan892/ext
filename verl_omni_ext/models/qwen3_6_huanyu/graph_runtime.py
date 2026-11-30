"""Emit one explicit proof of native ACL graph replay per wrapper instance."""

from functools import wraps
import os
import socket


def install_graph_replay_reporter():
    from vllm.forward_context import get_forward_context
    from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

    original = ACLGraphWrapper.__call__
    if getattr(original, "_huanyu_graph_replay_reporter", False):
        return

    @wraps(original)
    def call(self, *args, **kwargs):
        context = get_forward_context()
        entry = self.concrete_aclgraph_entries.get(context.batch_descriptor)
        replay = (context.cudagraph_runtime_mode == self.runtime_mode
                  and entry is not None and entry.aclgraph is not None)
        result = original(self, *args, **kwargs)
        if replay and not getattr(self, "_huanyu_graph_replay_reported", False):
            self._huanyu_graph_replay_reported = True
            print(f"[huanyu-graph] phase=replay_executed host={socket.gethostname()} pid={os.getpid()} "
                  f"mode={self.runtime_mode.name} tokens={context.batch_descriptor.num_tokens}", flush=True)
        return result

    call._huanyu_graph_replay_reporter = True
    ACLGraphWrapper.__call__ = call
