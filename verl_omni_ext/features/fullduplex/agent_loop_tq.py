"""双工专用 TransferQueue agent-loop worker。

原先「支持逐样本多模态 / 图片视频输入」的两层逻辑是通过 monkey patch 打在
``AgentLoopWorker`` / ``AgentLoopWorkerTQ`` / ``SingleTurnAgentLoop`` /
``AgentLoopBase`` 上的；双工训练现在固定走本文件的 ``AgentLoopWorkerTQDuplex``，
因此这里把与双工相关的两组逻辑收敛成显式重写方法：

  ``_run_agent_loop``           — 逐样本 sidecar（``duplex_meta``）注入。在实例化
                                  agent loop 之后、``run`` 之前把 sidecar 合进
                                  ``agent_loop.mm_processor_kwargs``，返回前再从
                                  ``output.mm_processor_kwargs`` 移除（driver 侧
                                  ``_compute_multi_modal_inputs`` / ``_compute_position_ids``
                                  会把它 splat 进 processor 调用）。
  ``_compute_multi_modal_inputs`` — Huanyu processor 桥：把 ``output.multi_modal_data``
                                  交给 ``HuanyuProcessor.build_multi_modal_inputs``，
                                  图片 / 视频 / 音频 input 才真正落到训练 batch。
  ``_strip_transfer_queue_payload`` — 写 TQ 前丢掉 rollout 专用音视频载荷
                                  （逐 chunk 音频 / PIL 帧 / ref 音频 / raw_prompt
                                  的 audio item），否则会随 rollout.n 在纯内存的
                                  SimpleStorage 里复制多份。

非 Huanyu 处理器走 ``super()``，行为与上游一致。本文件是双工 sidecar 注入的唯一
实现（原 ``rollout/_agent_loop_patch.py`` 已删除）。
"""

import inspect
import logging
import os
import random
from typing import Any

import hydra
import numpy as np
import ray

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopOutput,
    AgentLoopWorker,
    DictConfigWrap,
    ToolListWrap,
    _agent_loop_registry,
)
from verl.protocol import DataProto
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQ
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_attr

# 显式 import 触发 @register("duplex_streaming_agent")；只在
# DUPLEX_STREAMING_ASSEMBLY=1 时才会被选中，默认行为不变。
from . import streaming_agent_loop as _streaming_agent_loop  # noqa: F401

logger = logging.getLogger(__name__)

SIDECAR_KEY = "duplex_meta"
# 这些字段在 rollout 阶段已经消费完，写进 TransferQueue 只会把整段音频 / PIL 帧
# 随 rollout.n 复制多份（SimpleStorage 是纯内存），训练侧也不会读。
# prior 三键与 duplex_nqna_adapter._PRIOR_SIDECAR_KEYS 同源（数据集在
# _to_rollout_row 已 pop；这里兜底自定义行路径）。
_TQ_DROP_KEYS = ("context_msgs", "timeline", "ref_audio",
                 "prior_turns", "prior_text_chunks", "prior_unit_state_wrap")
_RUN_AGENT_LOOP_PARAMS = ("self", "sampling_params", "trajectory", "agent_name", "trace", "kwargs")

AgentLoopWorkerTQBase = AgentLoopWorkerTQ.__ray_actor_class__

_WARNED_ONCE: set[str] = set()

# 引擎故障摘除：同一 server 连续失败达到该值即从 GlobalRequestLoadBalancer 摘除。
# 2 而不是 1：单次网络抖动/瞬时超时不应永久砍掉 1/4 容量；连续 2 次几乎必然是
# 副本已死（verl-omni 的 evict_replica 只置 None 不重建，摘除后不会误伤活副本）。
_ENGINE_FAILURE_EVICT_THRESHOLD = 2


def _fail_count_key() -> str:
    return f"{__name__}._engine_fail_counts"


def _record_engine_failure_and_maybe_evict(server_manager, server_id: str) -> bool:
    """记录一次 engine 级失败；连续失败达阈值时把该 server 从 LB 摘除。

    死副本上的请求秒级失败、release 后 in-flight 立即归零，least-loaded 会持续
    把新请求优先路由给它——这正是日志里 40 个 prompt 全打在同一个死副本上的
    机制。摘除（``remove_servers``）后 ``acquire_server`` 不再选它，请求落到
    健康副本。摘空（全池移除）时 ``acquire_server`` 自己 raise "No available
    servers"，让上层 fail-fast，比静默挂死好。

    返回 True 表示该 server 已被摘除。
    """
    counts: dict[str, int] = getattr(server_manager, _fail_count_key(), None)
    if counts is None:
        counts = {}
        setattr(server_manager, _fail_count_key(), counts)
    counts[server_id] = counts.get(server_id, 0) + 1
    if counts[server_id] < _ENGINE_FAILURE_EVICT_THRESHOLD:
        return False
    load_balancer = getattr(server_manager, "_load_balancer", None)
    if load_balancer is None:
        return False
    try:
        # 生产 LB 是 Ray actor（``ray.remote(GlobalRequestLoadBalancer)``）；
        # 普通 Python 对象（单测/mock/无 Ray 形态）直接同步调用。
        remove = getattr(load_balancer, "remove_servers", None)
        if remove is None:
            return False
        if hasattr(remove, "remote"):
            remove.remote([server_id])
        else:
            remove([server_id])
    except Exception:  # noqa: BLE001 - LB 不可达时保留失败计数，下次再试
        logger.exception("failed to remove %s from load balancer", server_id)
        return False
    remaining = None
    try:
        get_all = load_balancer.get_all_servers
        if hasattr(get_all, "remote"):
            remaining = ray.get(get_all.remote())
        else:
            remaining = get_all()
    except Exception:  # noqa: BLE001 - 查询失败不阻塞主流程
        pass
    if remaining is not None and not remaining:
        raise RuntimeError(
            f"all rollout servers evicted (last: {server_id}); "
            "engine-level failure exhausted the pool — aborting instead of hanging"
        )
    logger.error(
        "engine failures on %s reached %d; evicted from load balancer (remaining=%s)",
        server_id,
        counts[server_id],
        remaining,
    )
    return True


def _clear_engine_failure(server_manager, server_id: str) -> None:
    """请求成功即清零该 server 的失败计数（瞬时抖动不累计）。"""
    counts: dict[str, int] | None = getattr(server_manager, _fail_count_key(), None)
    if counts:
        counts.pop(server_id, None)


# acquire→generate 的 per-task server_id 桥：asyncio.current_task() 做 key，
# 请求结束（成功/失败）都清理，避免 task 对象泄漏。
_TASK_SERVER_IDS: dict[object, str] = {}


def _warn_once(tag: str, message: str, *args: Any) -> None:
    """每进程只报一次：sidecar 断链要能被 grep 到，又不能逐样本刷屏。"""
    if tag in _WARNED_ONCE:
        return
    _WARNED_ONCE.add(tag)
    logger.warning(message, *args)
    # Ray worker 的 logging 可能没配置 handler，print 兜底保证可见。
    print(f"[verl-omni] WARNING {message % args}", flush=True)


def _assert_upstream_signature() -> None:
    """``_run_agent_loop`` 是上游方法体的显式拷贝，签名漂移时直接拒绝启动。

    只校验必需参数仍在（Ray tracing 可能注入额外参数，做精确比对会误报）。
    """
    params = set(inspect.signature(AgentLoopWorker._run_agent_loop).parameters)
    missing = [name for name in _RUN_AGENT_LOOP_PARAMS if name not in params]
    if missing:
        raise RuntimeError(
            f"AgentLoopWorker._run_agent_loop lost parameters {missing} "
            f"(current: {sorted(params)}). Update verl_omni_ext/features/fullduplex/agent_loop_tq.py "
            "for this verl version."
        )


_assert_upstream_signature()


@ray.remote
class AgentLoopWorkerTQDuplex(AgentLoopWorkerTQBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 本 worker 只服务双工 rollout：类与 output_mode 绑定，配错即拒绝启动。
        engine_kwargs = getattr(self.rollout_config, "engine_kwargs", None) or {}
        output_mode = (engine_kwargs.get("vllm_omni", {}) or {}).get("output_mode")
        if output_mode != "duplex":
            raise RuntimeError(
                "AgentLoopWorkerTQDuplex requires engine_kwargs.vllm_omni.output_mode='duplex', "
                f"got {output_mode!r}"
            )
        self._install_engine_failure_guard()

    def _install_engine_failure_guard(self) -> None:
        """给 ``llm_client.generate`` 装引擎故障感知：连续失败摘除 + 摘空 fail-fast。

        ``server_id`` 只在 ``_acquire_server`` 内部可见，所以用 per-request 状态：
        包一层 ``_acquire_server`` 记住「当前协程拿到的是哪台」，包一层
        ``generate`` 在异常时调摘除、成功时清零。失败计数挂在 llm_client 实例
        上（worker 单例，跨请求累积）。详见
        :func:`_record_engine_failure_and_maybe_evict`。
        """
        import asyncio

        client = self.llm_client
        if getattr(client, "_engine_failure_guard_installed", False):
            return
        client._engine_failure_guard_installed = True

        # 每个请求的 server_id 记在当前 task 上：generate 异常时取回。
        async def _acquire_with_tracking(*args, **kwargs):
            server_id, handle = await original_acquire(*args, **kwargs)
            _TASK_SERVER_IDS[asyncio.current_task()] = server_id
            return server_id, handle

        original_acquire = client._acquire_server
        client._acquire_server = _acquire_with_tracking

        original_generate = client.generate

        async def _generate_with_guard(*args, **kwargs):
            task = asyncio.current_task()
            try:
                output = await original_generate(*args, **kwargs)
            except (asyncio.CancelledError, KeyboardInterrupt):
                raise
            except Exception as exc:
                server_id = _TASK_SERVER_IDS.get(task)
                if server_id is not None:
                    evicted = _record_engine_failure_and_maybe_evict(client, server_id)
                    logger.warning(
                        "engine failure on server %s (%s); fail count tracked%s",
                        server_id,
                        type(exc).__name__,
                        "; evicted from load balancer" if evicted else "",
                    )
                raise
            else:
                server_id = _TASK_SERVER_IDS.get(task)
                if server_id is not None:
                    _clear_engine_failure(client, server_id)
                return output
            finally:
                _TASK_SERVER_IDS.pop(task, None)

        client.generate = _generate_with_guard
        logger.info("engine failure guard installed on llm_client (evict threshold=%d)", _ENGINE_FAILURE_EVICT_THRESHOLD)

    @staticmethod
    def _attach_duplex_sidecar(agent_loop, sidecar: dict) -> None:
        """把逐样本 sidecar 合进 agent loop 的 mm_processor_kwargs。

        重新绑定而非原地改：``continuous_token_builder`` 持有构造期的旧 dict。
        """
        agent_loop.mm_processor_kwargs = {
            **(agent_loop.mm_processor_kwargs or {}),
            SIDECAR_KEY: sidecar,
        }

    @staticmethod
    def _strip_transfer_queue_payload(kwargs: dict) -> dict:
        """删掉只服务于 rollout 的音视频载荷，避免它们进入 TransferQueue。

        ``AgentLoopWorkerTQ._agent_loop_postprocess`` 会把整个 ``kwargs`` 抄进 TQ
        记录（``field.update(kwargs)``），而这些字段在 ``agent_loop.run`` 之后已经
        没有消费者。``raw_prompt`` 保留消息结构（奖励 / 日志还会用），但去掉其中
        的 audio content item——它的 payload 就是整段波形。返回新 dict，不改调用方。
        """
        stripped = {key: value for key, value in kwargs.items() if key not in _TQ_DROP_KEYS}
        messages = stripped.get("raw_prompt")
        if isinstance(messages, list):
            stripped["raw_prompt"] = [
                {
                    **message,
                    "content": [
                        item
                        for item in message["content"]
                        if not (isinstance(item, dict) and item.get("type") == "audio")
                    ],
                }
                if isinstance(message.get("content"), list)
                else message
                for message in messages
            ]
        return stripped

    async def _run_agent_loop(
        self,
        sampling_params: dict[str, Any],
        trajectory: dict[str, Any],
        *,
        agent_name: str,
        trace: bool = True,
        **kwargs,
    ):
        # 与上游 AgentLoopWorker._run_agent_loop 同构；差异只在 sidecar 注入。
        sidecar = kwargs.pop(SIDECAR_KEY, None)
        if sidecar is None:
            _warn_once(
                "missing_sidecar",
                "duplex worker active but sample kwargs lack %r (keys=%s) — dataset did not emit duplex_meta",
                SIDECAR_KEY,
                sorted(kwargs),
            )

        # 流式逐 unit 拼接：unit input 进 response 区(0)，生成 token 进 response
        # 区(1)。默认关闭，保持旧 omni_single_turn_agent 行为。
        if os.environ.get("DUPLEX_STREAMING_ASSEMBLY", "0") == "1":
            agent_name = "duplex_streaming_agent"

        with rollout_trace_attr(
            step=trajectory["step"],
            sample_index=trajectory["sample_index"],
            rollout_n=trajectory["rollout_n"],
            validate=trajectory["validate"],
            name="agent_loop",
            trace=trace,
        ):
            assert agent_name in _agent_loop_registry, (
                f"Agent loop {agent_name} not registered, registered agent loops: {_agent_loop_registry.keys()}"
            )

            agent_loop_config = _agent_loop_registry[agent_name]
            agent_loop = hydra.utils.instantiate(
                config=agent_loop_config,
                trainer_config=DictConfigWrap(config=self.config),
                server_manager=self.llm_client,
                tokenizer=self.tokenizer,
                processor=self.processor,
                hf_model_type=self.hf_model_type,
                dataset_cls=self.dataset_cls,
                data_config=DictConfigWrap(self.config.data),
                tools=ToolListWrap(self.tools),
            )
            if sidecar is not None:
                # A prompt can be reused across rollout members.
                sidecar = dict(sidecar)
                # scheme01 打分身份：member 只在本层可见（_run_prompt 按
                # session_id=i 逐 member 发请求）；注进 sidecar 后与数据集侧
                # scheme01_source 同批流到 strategy/builder（真源，不用兜底 0）。
                sidecar["member"] = int(kwargs.get("session_id", 0) or 0)
                # policy_version 真源：batch["global_steps"]（trainer 构造 batch 时
                # 写入的生成版本）逐样本经 prompt 展开进 kwargs；strategy/builder
                # 据此组装 policy_version=global_steps-1，与 trainer 侧
                # validate_training_groups 的期望（self.global_steps-1）同源。
                _gs = kwargs.get("global_steps")
                sidecar["global_steps"] = int(_gs.item()) if hasattr(_gs, "item") else int(_gs or 0)
                if trajectory["validate"] and sidecar.get("scheme01_source"):
                    sidecar["scheme01_validation_step"] = int(trajectory["step"])
                self._attach_duplex_sidecar(agent_loop, sidecar)
            output: AgentLoopOutput = await agent_loop.run(sampling_params, **kwargs)
            # 全段 prefill 样本偶尔会返回空 response（例如整段都是 listen 且
            # 流在 decision 之前结束）。上游 postprocess 会对空 response_mask
            # 执行 rm_scores[-1]，IndexError 直接杀掉整个 batch；这里补一个
            # listen token 让空样本仍能进入训练/统计，不改变有内容样本。
            if not list(getattr(output, "response_ids", None) or []):
                listen_id = self.tokenizer.convert_tokens_to_ids("<|listen|>")
                if not isinstance(listen_id, int) or listen_id < 0:
                    raise RuntimeError(f"tokenizer has no <|listen|> token: {listen_id!r}")
                output.response_ids = [listen_id]
                output.response_mask = [1]
                output.response_logprobs = []
            # 兜底：decode 段里只要出现真实文本 token（assistant 回复），就必须
            # 参与 loss。assembly 的 framing/control token 仍保持 mask=0；这里只
            # 修正被错误标成 0 的普通文本 token，不把 listen/audio 占位拉进梯度。
            _ids = list(getattr(output, "response_ids", None) or [])
            _text_pos: list[int] = []
            if _ids:
                _special_names = (
                    "<|audio_start|>", "<|audio_end|>", "<unk>", "<unit>", "</unit>",
                    "<|listen|>", "<|speak|>", "<|chunk_eos|>", "<|turn_eos|>",
                    "<|tts_pad|>", "<|interrupt|>", "<|tts_bos|>", "<|im_start|>", "<|im_end|>",
                )
                _special = set()
                for _name in _special_names:
                    _tid = self.tokenizer.convert_tokens_to_ids(_name)
                    if isinstance(_tid, int) and _tid >= 0:
                        _special.add(_tid)
                _text_pos = [i for i, t in enumerate(_ids) if int(t) not in _special]
                if _text_pos:
                    _m = list(getattr(output, "response_mask", None) or [])
                    if len(_m) != len(_ids):
                        _m = [1 if i in set(_text_pos) else 0 for i in range(len(_ids))]
                    else:
                        _m = [1 if i in set(_text_pos) else int(_m[i]) for i in range(len(_ids))]
                    output.response_mask = _m
                    logger.debug(
                        "[duplex] rescued %d assistant text token(s) into response_mask "
                        "(response_len=%d, mask_sum=%d)",
                        len(_text_pos), len(_ids), sum(_m),
                    )
            _mask = list(getattr(output, "response_mask", None) or [])
            if not any(_mask):
                raise RuntimeError(
                    "[duplex] response_mask is all zero after assembly: "
                    f"response_len={len(getattr(output, 'response_ids', None) or [])}, "
                    f"first_ids={(list(getattr(output, 'response_ids', None) or [])[:16])}, "
                    f"text_positions={_text_pos[:16]}. "
                    "The engine produced no trainable decision/text token; reward will be "
                    "nonzero but actor loss/grad_norm stay zero. Refusing the silent "
                    "zero-gradient step."
                )
            # huanyu_metadata：官方 duplex_audio_sync trainer 的 validate_training_groups
            # 逐条读（identity 四元组 + scheme01 envelope + 音频指纹）。envelope 是
            # builder 在 rollout 侧产的 reply_meta，TQ 写回前在这里组装进 kwargs。
            if sidecar is not None:
                _rm = (getattr(output, "extra_fields", None) or {}).get("reply_meta") or []
                if _rm and isinstance(_rm[0], dict):
                    _m, _src = _rm[0], (sidecar.get("scheme01_source") or {})
                    kwargs["huanyu_metadata"] = {
                        "sample_id": _m.get("sample_id"),
                        "member": _m.get("member"),
                        "group_size": _m.get("group_size"),
                        "policy_version": _m.get("policy_version"),
                        "pcm_sha256": _src.get("pcm_sha256"),
                        "audio_sha256": _src.get("audio_sha256")
                        or (sidecar.get("audio_fingerprint") or {}).get("sha256"),
                        "unit_audio_sha256": _src.get("unit_audio_sha256"),
                        "scheme01": _m.get("scheme01"),
                    }
            # driver 侧会把 output.mm_processor_kwargs splat 进 processor 调用，
            # sidecar 必须在后处理前移除。
            mm_processor_kwargs = getattr(output, "mm_processor_kwargs", None)
            if isinstance(mm_processor_kwargs, dict):
                mm_processor_kwargs.pop(SIDECAR_KEY, None)
            # 后处理会把 kwargs 整体写进 TransferQueue；音视频载荷到此已无用。
            kwargs["_validate"] = bool(trajectory["validate"])
            return await self._agent_loop_postprocess(
                output, trajectory["validate"], **self._strip_transfer_queue_payload(kwargs)
            )

    def _compute_multi_modal_inputs(self, output, input_ids):
        """Huanyu 处理器桥；其他处理器完全走上游实现。"""
        processor = getattr(self, "processor", None)
        if getattr(processor, "_huanyu_training_processor", False):
            return processor.build_multi_modal_inputs(
                input_ids, output.multi_modal_data, getattr(output, "mm_processor_kwargs", None)
            )
        return super()._compute_multi_modal_inputs(output, input_ids)

    async def _compute_score(self, outputs: list[AgentLoopOutput], kwargs: dict) -> None:
        engine_kwargs = getattr(self.rollout_config, "engine_kwargs", None) or {}
        omni_kwargs = engine_kwargs.get("vllm_omni", {}) or {}
        output_mode = omni_kwargs.get("output_mode", "diffusion")
        if not output_mode == "duplex":
            return await super()._compute_score(self, outputs, kwargs)

        enable_async_reward = self.reward_loop_worker_handles is not None

        final_output = outputs[-1]
        if final_output.reward_score is None and enable_async_reward:
            timing = {}
            with simple_timer("compute_score", timing):
                extra = getattr(final_output, "extra_fields", None)
                if extra is None:
                    logger.warning("No duplex metadata")
                    return await super()._compute_score(self, outputs, kwargs)

                non_tensor_batch = {
                    **{k: np.array([v]) for k, v in kwargs.items()},
                }

                from verl_omni_ext.plugins.scheme01.meta import build_duplex_meta_info
                meta_info = build_duplex_meta_info(extra, kwargs)

                data = DataProto(
                    batch=None,
                    non_tensor_batch=non_tensor_batch,
                    meta_info=meta_info,
                )
                selected_reward_loop_worker_handle = random.choice(self.reward_loop_worker_handles)
                result = await selected_reward_loop_worker_handle.compute_score.remote(data)
                final_output.reward_score = result["reward_score"]
                final_output.extra_fields["reward_extra_info"] = result["reward_extra_info"]
            final_output.metrics.compute_score = timing["compute_score"]
            final_output.extra_fields["compute_score_time"] = timing["compute_score"]


class AgentLoopManagerTQDuplex(AgentLoopManagerTQ):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = AgentLoopWorkerTQDuplex
