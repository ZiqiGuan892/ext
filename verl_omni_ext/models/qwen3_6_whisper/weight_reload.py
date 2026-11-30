"""Use vLLM's reload lifecycle for already processed rollout parameters."""


def _load_audio_weights(model, weights):
    """Route native Whisper tensors through the active layerwise loaders.

    The thinker's audio load_state_dict bypasses vLLM's parameter loaders. During
    reload those parameters can be meta tensors, making a regular copy a no-op.
    Resolve each parameter afresh: finishing a layer can replace its parameters.
    """
    thinker = getattr(model, "thinker", None)
    remaining = []
    count = 0
    prefixes = (
        ("model.audio_encoder.", "apm"),
        ("model.audio_projection.", "audio_projection_layer"),
        ("apm.", "apm"),
        ("audio_projection_layer.", "audio_projection_layer"),
    )
    for name, value in weights:
        for prefix, module_name in prefixes:
            if not name.startswith(prefix):
                continue
            module = getattr(thinker, module_name, None)
            if module is None:
                raise ValueError(f"Cannot reload {name}: thinker.{module_name} is absent")
            relative = name[len(prefix):]
            path, _, leaf = relative.rpartition(".")
            layer = module.get_submodule(path) if path else module
            param = getattr(layer, leaf)
            loader = getattr(param, "weight_loader", None)
            if loader is None:
                raise RuntimeError(f"No layerwise weight loader for {name}")
            loader(param, value)
            count += 1
            break
        else:
            remaining.append((name, value))
    return remaining, count


def receive_layerwise_weights(model, model_config, receiver):
    from vllm.model_executor.model_loader.reload import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
    )

    # Model initialization already records canonical parameter metadata. The
    # reload API restores that layout and copies processed values back into the
    # existing kernel storage, including Ascend's transposed MoE weights.
    initialize_layerwise_reload(model)
    audio_count = 0

    def load_bucket(weights, is_last):
        nonlocal audio_count
        # Deferred loaders can retain one parameter until another bucket brings
        # the rest of its layer. IPC reuses the communication buffer after ACK.
        owned = [(name, value.clone()) for name, value in weights]
        remaining, count = _load_audio_weights(model, owned)
        audio_count += count
        if remaining:
            model.load_weights(remaining)

    receiver.receive_weights(on_bucket_received=load_bucket)
    # Runs deferred processing once, preserves untouched/frozen layers, and
    # restores parameter aliases. Do not run the global post-load pass again.
    finalize_layerwise_reload(model, model_config)
    meta = [name for name, value in model.named_parameters() if value.is_meta]
    if meta:
        raise RuntimeError(f"Reload left meta parameters: {meta[:8]}")
    print(f"[qwen36-reload] layerwise IPC weight update completed; audio_tensors={audio_count}", flush=True)
