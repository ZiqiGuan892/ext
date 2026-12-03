"""In-flight B800 prefill receipts and BF16 rows owned by one engine worker."""

from copy import deepcopy
from threading import Lock


# A missing client must not turn into an unbounded host-memory leak.
_MAX_PENDING_BYTES = 1024 ** 3
_pending_bytes = 0
_sessions = {}
_lock = Lock()


def put_unit(session_id, receipt, rows):
    from .scheme01_worker import _bf16_bits

    if not isinstance(session_id, str) or not session_id:
        raise ValueError("B800 input transfer requires a native session ID")
    index = receipt["unit_index"]
    shape = list(rows.shape)
    if (type(index) is not int or index < 0 or len(shape) != 2 or shape[0] != 12
            or shape[1] < 1 or shape != receipt["encoder_input"]["embedding_shape"]):
        raise ValueError(f"Invalid B800 input shape or unit index for {session_id}: {index}, {shape}")
    # Copy just the audio rows. Keeping a tensor view here would pin the
    # complete prefill tensor and its device storage until session close.
    data = _bf16_bits(rows).tobytes()
    global _pending_bytes
    with _lock:
        units = _sessions.get(session_id, [])
        if index < len(units):
            if units[index] != (receipt, data):
                raise ValueError(f"Conflicting repeated B800 prefill for {session_id} unit {index}")
            return
        if index != len(units):
            raise ValueError(f"Out-of-order B800 prefill for {session_id}: expected {len(units)}, got {index}")
        if units and len(data) != len(units[0][1]):
            raise ValueError(f"B800 audio width changed in {session_id} at unit {index}")
        if _pending_bytes + len(data) > _MAX_PENDING_BYTES:
            raise RuntimeError(
                f"B800 TP0 pending audio exceeds {_MAX_PENDING_BYTES} bytes. "
                "Reduce concurrent rollout sessions or check for interrupted session transfers."
            )
        units.append((deepcopy(receipt), data))
        _sessions[session_id] = units
        _pending_bytes += len(data)


def b800_take_inputs(self, session_id: str, unit_count: int, *, allow_pending: bool = False):
    """RPC on every TP rank. Only the rank owning this session returns data."""
    if type(unit_count) is not int or unit_count < 1:
        raise ValueError(f"Invalid B800 unit count: {unit_count}")
    global _pending_bytes
    with _lock:
        units = _sessions.get(session_id)
        if units is None:
            return None
        if allow_pending and len(units) < unit_count:
            # The engine worker must return to its forward loop to publish the remaining units.
            return {"session_id": session_id, "pending_units": len(units)}
        if len(units) != unit_count:
            raise ValueError(f"Incomplete B800 transfer for {session_id}: got {len(units)}, expected {unit_count}")
        receipts = [receipt for receipt, _ in units]
        shape = [unit_count, *receipts[0]["encoder_input"]["embedding_shape"]]
        payload = b"".join(data for _, data in units)
        del _sessions[session_id]
        _pending_bytes -= len(payload)
    return {"session_id": session_id, "units": receipts, "shape": shape, "bf16": payload}


def discard_session(session_id):
    global _pending_bytes
    with _lock:
        units = _sessions.pop(session_id, ())
        _pending_bytes -= sum(len(data) for _, data in units)


def b800_discard_inputs(self, session_id: str):
    """RPC releasing any rows left after cancellation, partial prefill or error."""
    from . import context_worker_buffer
    context_worker_buffer.discard(session_id)
    discard_session(session_id)


def b800_input_transport_probe(self):
    """Verify that this engine's collective RPC preserves raw binary results."""
    return b"B800\x00\xff"


def install_rpc(worker_cls):
    from .context_worker_buffer import b800_context_live_tokens, b800_take_context_inputs

    for method in (b800_input_transport_probe, b800_take_inputs, b800_discard_inputs,
                   b800_take_context_inputs, b800_context_live_tokens):
        existing = getattr(worker_cls, method.__name__, None)
        if existing is not None and existing is not method:
            raise RuntimeError(f"Conflicting B800 worker RPC on {worker_cls.__name__}: {method.__name__}")
        if existing is None:
            setattr(worker_cls, method.__name__, method)
