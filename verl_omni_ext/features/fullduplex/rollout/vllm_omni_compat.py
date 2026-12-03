"""把原 ``../vllm-omni`` 工作树里的 RL bring-up 改动迁进 ext（服务进程侧）。

这些改动原本是直接改 fork 源码的未提交 diff；fork 现在只读（Huanyu 用
``vllm-omni-xy``），所以按 ext 的 L2 规范在运行时注入，不新增 L3 gate：

- ``Orchestrator._route_output``：1-stage duplex 图里 stage 0 就是终态，原生
  ``decide_output`` 的闸门会把每个结束的 listen 段跳过（先算决策、再决定是否
  跳过 raw enqueue）。不补这条，stage-0 listen 决策永远到不了客户端。
- ``MiniCPMO45DataPlaneSession.project_output`` /
  ``MiniCPMO50DataPlaneSession.project_output``：text-only 引擎没有音频 chunk
  承载转写文本，``auto_responds`` 分支直接 ``return``；补成按 unit 发
  ``segment_text_delta``。
- ``CHUNK_METADATA_KEYS``：``duplex_prompt_token_ids`` / ``duplex_token_offset``
  是每 handoff 的完整快照，必须替换而不是逐 chunk 拼接。

进程内要求：本模块在 ``_server_patch.install_server_patch`` 里安装，运行在
vLLM-Omni 引擎/服务进程里；模型 worker 侧的补丁在
``_vllm_omni_worker_patch``。目标是第三方（vllm_omni），符合 L2 准入规则。
全部 fail-closed：目标方法/成员不存在或签名漂移就 raise，不静默跳过。
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping
from typing import Any

from verl_omni_ext._patchkit import idempotent_patch

logger = logging.getLogger(__name__)

# duplex_real_stream_token_ids：引擎真实流（req_state.prompt_token_ids 全量），
# worker 逐 forward 更新的完整快照——替换语义，绝不逐 chunk 拼接。
_EXTRA_CHUNK_METADATA_KEYS = frozenset(
    {"duplex_prompt_token_ids", "duplex_token_offset", "duplex_real_stream_token_ids"}
)
_METADATA_FLAG = "_verl_omni_ext_chunk_metadata_patch"

_ORCHESTRATOR_MODULE = "vllm_omni.engine.orchestrator"
_DATA_PLANE_MODULES = {
    "45": "vllm_omni.experimental.fullduplex.minicpmo45.data_plane",
    "50": "vllm_omni.experimental.fullduplex.minicpmo50.data_plane",
}


def install_chunk_metadata_keys() -> bool:
    """把两个 duplex snapshot key 加进 CHUNK_METADATA_KEYS。

    模块内所有函数都按模块全局名读取该集合，因此整体替换一次即可。frozenset
    不能挂标志位，这里自己维护幂等标志。
    """
    module = importlib.import_module("vllm_omni.outputs.multimodal_accumulation")
    if getattr(module, _METADATA_FLAG, False):
        return True
    keys = getattr(module, "CHUNK_METADATA_KEYS", None)
    if not isinstance(keys, frozenset):
        raise RuntimeError(
            "vllm_omni.outputs.multimodal_accumulation.CHUNK_METADATA_KEYS missing or not a frozenset; "
            "the duplex snapshot-key patch cannot be applied."
        )
    missing = _EXTRA_CHUNK_METADATA_KEYS - keys
    if not missing:
        setattr(module, _METADATA_FLAG, True)
        return True
    module.CHUNK_METADATA_KEYS = keys | _EXTRA_CHUNK_METADATA_KEYS
    setattr(module, _METADATA_FLAG, True)
    logger.info("vllm_omni duplex snapshot metadata keys installed: %s", sorted(missing))
    return True


async def _route_output(self, stage_id, replica_id, output, req_state, stage_metrics) -> None:
    """``Orchestrator._route_output`` 的 1-stage 超集：先算决策，再决定是否跳过。"""
    from vllm.sampling_params import RequestOutputKind
    from vllm_omni.engine.messages import OutputMessage, StageMetricsMessage

    req_id = output.request_id
    finished = output.finished
    submit_ts = req_state.stage_submit_ts.get(stage_id)
    segment_finished = req_state.streaming.enabled and req_state.streaming.segment(stage_id).finished
    if finished and self._cfg_tracker.is_companion(req_id):
        self._cfg_tracker.set_companion_output(req_id, output)
        await self._handle_cfg_companion_ready(req_id)
        await self._cleanup_request_ids([req_id])
        return

    request_finished = False
    if finished and self.stage_pools[stage_id].final_output and not segment_finished:
        req_state.finished_final_output_stage_ids.add(stage_id)
        final_output_stage_ids = req_state.final_output_stage_ids or {req_state.final_stage_id}
        request_finished = final_output_stage_ids.issubset(req_state.finished_final_output_stage_ids)
    is_duplex_stage0_segment = (
        stage_id == 0 and self._is_duplex_session_request(req_state) and req_state.streaming.segment(0).finished
    )
    # 与上游的差异：1-stage 图里 stage 0 即终态，``_duplex_output_decision`` 的
    # 闸门（stage_id >= final_stage_id）会跳过每个结束段；先解决策，只有决策
    # 真的产生了（走 direct 通道）才跳过 raw enqueue。否则让结束段流出去，消费
    # 侧才能看到 listen/speak token。
    duplex_output_decision = self._duplex_output_decision(stage_id, output, req_state)
    if self.stage_pools[stage_id].final_output and not (
        is_duplex_stage0_segment and duplex_output_decision is not None
    ):
        await self.output_async_queue.put(
            OutputMessage(
                request_id=req_id,
                stage_id=stage_id,
                replica_id=replica_id,
                engine_outputs=output,
                metrics=stage_metrics,
                finished=(
                    request_finished
                    or (
                        self._is_duplex_session_request(req_state)
                        and req_state.streaming.segment(stage_id).finished
                    )
                ),
                stage_submit_ts=submit_ts,
            )
        )
    elif stage_metrics is not None:
        await self.output_async_queue.put(
            StageMetricsMessage(
                request_id=req_id,
                stage_id=stage_id,
                replica_id=replica_id,
                metrics=stage_metrics,
                stage_submit_ts=submit_ts,
            )
        )

    if self._pd_pair is not None and finished and stage_id == self._pd_pair[0]:
        kv_params = getattr(output, "kv_transfer_params", None)
        if kv_params is not None:
            self._pd_kv_params[req_id] = kv_params if isinstance(kv_params, dict) else dict(kv_params)
        req_state.pd_prefill_multimodal_output = getattr(output, "multimodal_output", None)

    if duplex_output_decision is not None:
        await self._emit_duplex_direct_output(
            stage_id,
            req_id,
            output,
            duplex_output_decision,
            stage_metrics,
            submit_ts,
        )
        return

    if (
        (finished or segment_finished)
        and stage_id < req_state.final_stage_id
        and (not self.async_chunk or not self._stage_receives_async_chunks(stage_id + 1))
        and (not self._next_stage_already_submitted(stage_id, req_state) or req_state.streaming.enabled)
    ):
        if (
            finished
            and self._cfg_tracker.has_companions(req_id)
            and not self._cfg_tracker.all_companions_done(req_id)
        ):
            self._cfg_tracker.defer_parent(req_id, output, stage_id)
        else:
            stage_params = req_state.sampling_params_list[stage_id]
            final_only_finished = (
                req_state.streaming.enabled
                and finished
                and getattr(stage_params, "output_kind", None) == RequestOutputKind.FINAL_ONLY
            )
            await self._forward_to_next_stage(
                req_id,
                stage_id,
                output,
                req_state,
                src_replica_id=replica_id,
                is_streaming_session=req_state.streaming.enabled,
                is_final_update=final_only_finished,
            )
            if (
                req_state.streaming.enabled
                and finished
                and not final_only_finished
                and not self._is_duplex_session_request(req_state)
            ):
                await self._forward_to_next_stage(
                    req_id,
                    stage_id,
                    output,
                    req_state,
                    src_replica_id=replica_id,
                    is_streaming_session=True,
                    is_final_update=True,
                )

    if request_finished and not self._is_duplex_session_request(req_state):
        await self._cleanup_request_ids([req_id, *self._cfg_tracker.cleanup_parent(req_id)])


@idempotent_patch(
    name="vllm_omni_orchestrator_stage0_duplex_decision",
    target_module=_ORCHESTRATOR_MODULE,
    target_attr="Orchestrator",
    fingerprint="vllm_omni-xy",
    expected_signature="_route_output",
    probe_signature=True,
)
def _patch_route_output(original, __patch_signature__=None):
    del original, __patch_signature__
    return _route_output


def _token_row(value: Any) -> list[int] | None:
    """把 wire 上的 tensor / 行列表摊平成单个请求的 token 列表。"""
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            value = tolist()
        except Exception:  # noqa: BLE001 - wire boundary
            return None
    if not isinstance(value, (list, tuple)) or not value:
        return None
    if isinstance(value[0], (list, tuple)):
        value = value[0]
    try:
        return [int(token) for token in value]
    except (TypeError, ValueError):
        return None


def _prompt_metadata_for_output(module: Any, output: Any) -> dict[str, object]:
    """从 data-plane output 提取 prior/live exact prompt 元数据。

    该逻辑原本在 vllm-omni 的 data_plane.py 内；迁到 compat 后服务进程
    不需要维护上游源码 diff。只读取引擎已有的 wire 字段，不改写输出。
    """
    sources: list[Mapping[str, object]] = []
    direct_decision = module.get_duplex_output_decision(output)
    direct_metadata = getattr(direct_decision, "metadata", None)
    if isinstance(direct_metadata, Mapping):
        sources.append(direct_metadata)
    for attr_name in ("multimodal_output", "_multimodal_output", "_custom_output"):
        value = getattr(output, attr_name, None)
        if isinstance(value, Mapping):
            sources.append(value)
    outputs = getattr(output, "outputs", None)
    completion = outputs[0] if isinstance(outputs, list) and outputs else None
    completion_mm = getattr(completion, "multimodal_output", None) if completion is not None else None
    if isinstance(completion_mm, Mapping):
        sources.append(completion_mm)

    content: list[int] | None = None
    unit: list[int] | None = None
    for source in sources:
        if content is None:
            content = _token_row(source.get("duplex_prompt_token_ids"))
        if unit is None:
            value = source.get("duplex_unit_input_ids")
            if value is None:
                value = source.get("input_token_ids")
            unit = _token_row(value)
    if not content:
        return {}
    result: dict[str, object] = {"duplex_prompt_token_ids": content}
    if unit:
        result["duplex_unit_input_ids"] = unit
        if len(unit) <= len(content) and content[-len(unit):] == unit:
            result["duplex_token_offset"] = len(content) - len(unit)
    return result


def _wrap_project_output(original):
    """原生成器跑完后，若什么也没产出且是 text-only auto_responds，补发 delta。"""

    def project_output(self, output, *, context=None):
        module = importlib.import_module(self.__class__.__module__)
        prompt_meta = _prompt_metadata_for_output(module, output)
        emitted = False
        for item in original(self, output, context=context):
            emitted = True
            if prompt_meta and isinstance(item, Mapping):
                merged = dict(item)
                merged.update(prompt_meta)
                yield merged
            else:
                yield item
        if emitted:
            return
        yield from _maybe_emit_text_delta(self, output, context)

    return project_output


def _maybe_emit_text_delta(self, output, context):
    module = importlib.import_module(self.__class__.__module__)
    ctx = context or module.__dict__[
        "MiniCPMO45DataPlaneContext"
        if "minicpmo45" in module.__name__
        else "MiniCPMO50DataPlaneContext"
    ]()
    if not getattr(ctx, "auto_responds", False):
        return

    request_id = getattr(output, "request_id", None)
    if not isinstance(request_id, str) or not request_id:
        return
    request_state = self._requests.get(request_id)
    if request_state is None:
        return

    outputs = getattr(output, "outputs", None)
    completion = outputs[0] if isinstance(outputs, list) and outputs else None
    text = getattr(completion, "text", "") if completion is not None else ""
    direct_decision = module.get_duplex_output_decision(output)
    direct_metadata = getattr(direct_decision, "metadata", None)
    mm_output: object | None
    if isinstance(direct_metadata, Mapping):
        mm_output = direct_metadata
    else:
        mm_output = getattr(output, "multimodal_output", None)
    if not isinstance(mm_output, Mapping):
        mm_output = getattr(completion, "multimodal_output", {}) if completion is not None else {}
    if not mm_output:
        inner_output = getattr(output, "request_output", None)
        if inner_output is not None and inner_output is not output:
            inner_mm_output = getattr(inner_output, "multimodal_output", None)
            if isinstance(inner_mm_output, Mapping) and inner_mm_output:
                mm_output = inner_mm_output
            else:
                inner_outputs = getattr(inner_output, "outputs", None)
                inner_completion = inner_outputs[0] if isinstance(inner_outputs, list) and inner_outputs else None
                inner_mm_output = (
                    getattr(inner_completion, "multimodal_output", None) if inner_completion is not None else None
                )
                if completion is None and inner_completion is not None:
                    completion = inner_completion
                    text = getattr(inner_completion, "text", "") or text
                if isinstance(inner_mm_output, Mapping):
                    mm_output = inner_mm_output
    mm_output = dict(mm_output) if isinstance(mm_output, Mapping) else {}

    # 音频/latent 存在时走上游自己的 audio 分支（它会 yield），不是这里要补的洞。
    if any(key in mm_output for key in ("audio", "model_outputs", "latent")):
        return

    mm_text = module._llm_output_text(mm_output)
    if mm_text:
        text = mm_text
    elif getattr(request_state, "uses_segment_text_metadata", False):
        text = ""
    if not isinstance(text, str) or not text:
        return

    output_turn_id = module.output_turn_id_from_metadata(mm_output)
    output_epoch = module.output_epoch_from_metadata(mm_output)
    expected_turn_id = ctx.active_response_turn_id
    stale_turn = expected_turn_id is not None and output_turn_id is not None and output_turn_id < expected_turn_id
    if expected_turn_id is None and output_turn_id is not None:
        stale_turn = output_turn_id < ctx.turn_id
    stale_epoch = output_epoch is not None and output_epoch != ctx.epoch
    if stale_turn or stale_epoch:
        return

    finished = bool(getattr(output, "finished", False))
    token_ids = module._completion_token_ids(completion)
    if module._native_decision(completion, mm_output, token_ids=token_ids, finished=finished) == "listen":
        return

    text_turn_id = output_turn_id if output_turn_id is not None else ctx.turn_id
    delta_text = self.segment_text_delta(request_id, text, turn_id=text_turn_id)
    if not delta_text:
        return

    unit_end_of_turn = module._bool_metadata(mm_output, ("turn_end", "end_of_turn"), default=False)
    result = module._runtime_result(
        stage_role="llm",
        is_listen=False,
        data_plane_request_id=request_id,
        text=delta_text,
        audio_data="",
        end_of_turn=unit_end_of_turn,
    )
    stage_metrics = module._output_stage_metrics(output)
    if stage_metrics is not None:
        result["stage_metrics"] = stage_metrics
    if output_turn_id is not None:
        result["model_turn_id"] = output_turn_id
    yield result


def _patch_data_plane_45(original, __patch_signature__=None):
    del __patch_signature__
    return _wrap_project_output(original)


def _patch_data_plane_50(original, __patch_signature__=None):
    """text-only auto_responds 的空产出兜底。

    上游（tmp-fix 分支）的 ``project_output`` 已带完整的 auto_responds 文本投影
    （正常路径直接发 delta，含 stale turn / tts_eos 处理）；本 wrapper 只在
    原生产出为空时补发 delta，与非空产出互斥——对 tmp-fix 是低风险冗余兜底，
    保留以兼容无内联投影的旧 fork。
    """
    del __patch_signature__
    return _wrap_project_output(original)


_patch_data_plane_45 = idempotent_patch(
    name="vllm_omni_minicpmo45_auto_responds_text_delta",
    target_module=_DATA_PLANE_MODULES["45"],
    target_attr="MiniCPMO45DataPlaneSession",
    fingerprint="vllm_omni-xy",
    expected_signature="project_output",
    probe_signature=True,
)(_patch_data_plane_45)

_patch_data_plane_50 = idempotent_patch(
    name="vllm_omni_minicpmo50_auto_responds_text_delta",
    target_module=_DATA_PLANE_MODULES["50"],
    target_attr="MiniCPMO50DataPlaneSession",
    fingerprint="vllm_omni-xy",
    expected_signature="project_output",
    probe_signature=True,
)(_patch_data_plane_50)


def install_vllm_omni_compat() -> bool:
    """安装服务进程侧全部补丁；任何目标缺失/漂移都直接 raise。"""
    install_chunk_metadata_keys()
    applied = {
        "chunk_metadata_keys": True,
        "orchestrator_route_output": _patch_route_output(),
        "minicpmo45_data_plane": _patch_data_plane_45(),
        "minicpmo50_data_plane": _patch_data_plane_50(),
    }
    failed = [name for name, ok in applied.items() if not ok]
    if failed:
        raise RuntimeError(f"vllm_omni duplex compat patches not applied: {failed}")
    return True


__all__ = ["install_chunk_metadata_keys", "install_vllm_omni_compat"]
