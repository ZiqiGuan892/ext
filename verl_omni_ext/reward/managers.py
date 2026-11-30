"""
Reward Manager 注册

通过 verl 的 @register(name) 装饰器注册到 REWARD_MANAGER 字典。
verl 在运行时通过 reward_model.reward_manager 配置字段查找。

用法（config.yaml）：
  reward:
    reward_model:
      reward_manager: audio_quality_reward
"""
import asyncio
import copy
import logging
import os
import inspect
from dataclasses import replace
from typing import Optional
import numpy as np
import time
from pathlib import Path
import json

from verl import DataProto
from verl_omni_ext.reward.duplex_audio.reward_plugin import RewardInput


logger = logging.getLogger(__name__)


def _import_reward_registry():
    """延迟 import verl 的 reward 注册表

    verl 的 reward_loop 是实验性模块，可能没装。
    用 try/except 降级，不影响其他模块。
    """
    try:
        from verl.experimental.reward_loop.reward_manager.registry import register
        from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
        return register, RewardManagerBase
    except ImportError:
        logger.warning("verl reward_loop not available, reward managers not registered")
        return None, None


register, RewardManagerBase = _import_reward_registry()


if register is not None and RewardManagerBase is not None:
    @register("audio_quality_reward")
    class AudioQualityRewardManager(RewardManagerBase):
        """音频质量 reward 管理器

        使用音频质量指标（MCD、F0 相关性、频谱损失）计算 reward。
        适用于 omni 模型的音频输出评估。

        与文本 reward 的区别：
        - 文本 reward：基于规则或 LLM 打分
        - 音频 reward：需要信号处理（MCD、F0、频谱）
        """

        def __init__(self, config=None):
            self.config = config or {}
            self.mcd_weight = self.config.get("mcd_weight", 0.4)
            self.f0_weight = self.config.get("f0_weight", 0.3)
            self.spectral_weight = self.config.get("spectral_weight", 0.3)

        def compute_reward(self, generated_audio, target_audio, **kwargs):
            """计算音频 reward

            Args:
                generated_audio: 生成的音频
                target_audio: 目标音频

            Returns:
                float: 综合 reward 分数 (0-1)
            """
            # MCD（梅尔倒谱失真，越小越好）
            mcd_score = self._compute_mcd(generated_audio, target_audio)
            # F0 相关性（越大越好）
            f0_score = self._compute_f0_correlation(generated_audio, target_audio)
            # 频谱损失（越小越好）
            spectral_score = self._compute_spectral_loss(generated_audio, target_audio)

            reward = (
                self.mcd_weight * mcd_score
                + self.f0_weight * f0_score
                + self.spectral_weight * spectral_score
            )
            return float(reward)

        def _compute_mcd(self, gen, tgt):
            """MCD → 转换为 0-1 分数"""
            return 0.5  # 实现省略

        def _compute_f0_correlation(self, gen, tgt):
            """F0 相关性"""
            return 0.5  # 实现省略

        def _compute_spectral_loss(self, gen, tgt):
            """频谱损失 → 转换为 0-1 分数"""
            return 0.5  # 实现省略

    @register("stream_reward")
    class StreamingRewardManager(RewardManagerBase):
        """流式（timeline 驱动）奖励管理器：拆包 streaming_meta，调用
        ``stream_reward.StreamingRewardFunction.compute`` 打分，结果按 verl 协议回流。"""

        def __init__(
            self,
            config,
            tokenizer,
            compute_score=None,
            reward_router_address: Optional[str] = None,
            reward_model_tokenizer=None,
        ):
            super().__init__(config, tokenizer, compute_score)
            from verl.utils.reward_score import default_compute_score
            self.compute_score = compute_score or default_compute_score
            self.is_async_reward_score = inspect.iscoroutinefunction(self.compute_score)
            self.reward_router_address = reward_router_address
            self.reward_model_tokenizer = reward_model_tokenizer

            _rm_model_url_env = os.getenv("LLM_EVALUATOR_URL")
            if not _rm_model_url_env and reward_router_address:
                os.environ["LLM_EVALUATOR_URL"] = "http://" + reward_router_address + "/v1/chat/completions"
                os.environ["LLM_EVALUATOR_MODEL"] = self.config.reward.reward_model.model_path
                os.environ.pop("LLM_EVALUATOR_API_KEY", None)

            rollout_config = self.config.actor_rollout_ref.rollout
            from .streaming_reward import StreamingRewardFunction
            self.streaming_reward_fn = StreamingRewardFunction(rollout_config, self.tokenizer)

        async def run_single(self, data: DataProto) -> dict:
            t_start_all = time.time()
            meta_info = data.meta_info
            reply_meta = meta_info.get("reply_meta") or []
            qa = meta_info.get("qa") or []
            observed_until_t = meta_info.get("observed_until_t")
            global_steps = meta_info.get("global_steps")

            try:
                score, extra = await self.streaming_reward_fn.compute(
                    reply_meta=reply_meta,
                    qa=qa,
                    observed_until_t=observed_until_t,
                    global_step=global_steps,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("streaming reward computation failed: %s", e)
                return {"reward_score": 0.0, "reward_extra_info": {}}

            logger.info(
                "streaming reward global_step=%s score=%s elapsed=%.3fs",
                global_steps, score, time.time() - t_start_all,
            )

            extra = {k: v for k, v in (extra or {}).items() if isinstance(v, (int, float, bool))}
            return {"reward_score": float(score), "reward_extra_info": extra or {}}

        async def _run_single_rule_based(self, data: DataProto) -> dict:
            """非流式样本的规则打分回落路径：同NaiveRewardManager.run_single"""
            data = data[-1:]  # for multi-sequence outputs, we only compute reward based on the last sequence
            data_item = data[0]
            response_ids = data_item.batch["responses"]
            response_length = response_ids.shape[-1]
            valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            data_source = data_item.non_tensor_batch["data_source"]
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            tool_extra_fields = data_item.non_tensor_batch.get("tool_extra_fields", None)
            if tool_extra_fields is not None:
                extra_info.update(tool_extra_fields.items())

            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            rollout_reward_scores = data_item.non_tensor_batch.get("reward_scores", {})
            extra_info["num_turns"] = num_turns
            extra_info["rollout_reward_scores"] = rollout_reward_scores

            response_str = await self.loop.run_in_executor(
                None, lambda: self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            )

            extra_reward_kwargs = (
                {
                    "reward_router_address": self.reward_router_address,
                    "reward_model_tokenizer": self.reward_model_tokenizer,
                }
                if self.reward_router_address is not None
                else {}
            )
            if self.is_async_reward_score:
                result = await self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                    **extra_reward_kwargs,
                )
            else:
                result = await self.loop.run_in_executor(
                    None,
                    lambda: self.compute_score(
                        data_source=data_source,
                        solution_str=response_str,
                        ground_truth=ground_truth,
                        extra_info=extra_info,
                        **extra_reward_kwargs,
                    ),
                )

            reward_extra_info = {}

            score: float
            if isinstance(result, dict):
                score = result["score"]
                for key, value in result.items():
                    reward_extra_info[key] = value
            else:
                score = result
                reward_extra_info["acc"] = score

            return {"reward_score": score, "reward_extra_info": reward_extra_info}


    @register("duplex_audio_reward")
    class DuplexAudioRewardManager(RewardManagerBase):
        """双工音频奖励管理器。
        run_single 从 ``data.meta_info['streaming_meta']`` 拆包，与 stream_reward 的
        meta_info 协议一致；评分结果按 verl 协议回流。
        """

        def __init__(
            self,
            config,
            tokenizer,
            compute_score=None,
            reward_router_address: Optional[str] = None,
            reward_model_tokenizer=None,
        ):
            super().__init__(config, tokenizer, compute_score)
            if compute_score is None:
                raise ValueError(
                    "duplex_audio_reward requires reward.custom_reward_function.path/name"
                )
            self.compute_score = compute_score
            self.reward_router_address = reward_router_address
            self.reward_model_tokenizer = reward_model_tokenizer
            score_config_path = os.environ.get('SCHEME01_SCORE_HTTP_CONFIG')
            http_config = json.loads(Path(score_config_path).read_text())
            self.score_http_config = {
                'token': Path(http_config['token_file']).read_text().strip(),
                'run_id': http_config['run_id'],
                'url': http_config['url'],
            }

            self.missing_reward_mask = os.environ.get('MISSING_REWARD_MASK', '').strip().lower() in ('1', 'true', 'yes')
            self.debug_missing_reward_sample = (os.environ.get('DEBUG_MISSING_REWARD_SAMPLE') or '').strip() or None


        @staticmethod
        def _mock_reward_sample(sample: RewardInput) -> RewardInput:
            """数据集/rollout 产出尚未对齐 reward 契约，mock 兜底构造完整 RewardInput。

            输入 ``sample`` 由 run_single 现场拆出，meta_info 缺 scheme01 envelope
            时没有任何可用信息——本函数**无视入参内容**，按
            ``huanyu_rl_share_20261117/duplex_rl_Reward输入分析.html`` 的键级契约
            （8 字段 + context['scheme01'] envelope 键树）从常量构造一份自洽夹具：

            * identity 四元组与 envelope['identity'] 同源构造（b02 强制相等）；
            * decisions/observation_end_ms 同一 event_clock helper 生成（b02
              独立同式复核 decision_time_ms，必须与引擎同式）；
            * events 逐条镜像 decisions 且 audit.unit_index 序列 0..n-1（防伪校验）；
            * actions 含首响见证（onset 处 SPEAK=248089 + loss_mask/sampled/非 greedy）；
            * gt 与 envelope['ground_truth'] deepcopy（b02 实际读取处）。

            输出显式带 ``mock=True``，是工程夹具，绝不能当 reward 用；打分仍由
            compute_score 服务端完成，mock 只保证链路能跑通、诊断能落盘。
            """
            # ---- 契约常量（对齐分析文档的示例值）----
            unit_ms = 960                     # engine.spec.unit_ms
            speak_token_id = 248089           # SPEAK（b02 首响判定核心）
            shared_prefix_units = 7          # = case['resume_unit']
            stop_unit = 9                    # turn_eos 所在 unit
            onset_unit = 8                   # 首个正文 speak unit（相对 legal[0] 等 1 格）
            target_event_id = 'user_3'
            sample_id = 'mock_sample'
            member, group_size, policy_version = 0, 8, 0   # rollout.n 正式=8

            def event_clock(unit: int) -> float:
                # 与 scheme01_b02.event_clock 逐字同式（scheme01_b02.py:20-21）：
                # (unit+1)*960，仅 (unit+1)%31==0 的 flush unit 不加 80
                return (unit + 1) * unit_ms + (0 if (unit + 1) % 31 == 0 else 80)

            ground_truth = {
                'original_messages': [
                    {'role': 'user', 'content': '我需要你帮我处理一个订单查询',
                     'start': shared_prefix_units * unit_ms / 1000,
                     'end': onset_unit * unit_ms / 1000},
                ],
                'opportunities': [{
                    'kind': 'interruption',           # T 适用；ready 下界 = end_ms
                    'event_id': target_event_id,    # 与 envelope.target_event_id 比对
                    'user_text': '我需要你帮我处理一个订单查询',
                    'message_index': 0,
                    'original_tags': {'speaker': 'user', 'addressee': 'assistant'},
                    'start_ms': event_clock(shared_prefix_units - 1),   # 6800：须 ≥ times[prefix_units-1]（reward:86 边界钟值约束）
                    'end_ms': 7680,                  # ready = end_ms，legal[0]=unit 7
                    'event_annotation': {},         # semantic_* 才需要 semantic_complete_at_s
                }],
                'evaluation': {
                    'schema': 'scheme01_validation_v1',
                    'source': 'humandial',
                    'expected_tag': 'C_RESPOND',
                },
            }

            # ---- envelope：b02 唯一决定性输入（context['scheme01']）----
            decisions = []
            for unit in range(stop_unit + 1):
                is_onset = unit == onset_unit
                decisions.append({
                    'unit_index': unit,
                    'decision_time_ms': event_clock(unit),
                    'text': '好的，我来处理' if is_onset else '',
                    'token_ids': [speak_token_id] if is_onset else [],
                    'turn_eos': unit == stop_unit,
                    'kind': 'speak_done' if is_onset else 'listen',
                    'phase': 'prefix' if unit < shared_prefix_units else 'window',
                })

            envelope = {
                'schema': 'huanyu_scheme01_live_v2',
                'mock': True,                  # 显式夹具标记，绝不能当 reward 用
                'identity': {
                    'sample_id': sample_id,
                    'member': member,
                    'group_size': group_size,
                    'policy_version': policy_version,
                },
                'target_event_id': target_event_id,
                'shared_prefix_units': shared_prefix_units,
                'stop_unit': stop_unit,
                'ground_truth': copy.deepcopy(ground_truth),
                'trajectory': {
                    'view': 'single_event',
                    'window_contract': 'target_event_turn_eos_u2o_state_v4',
                    'stop_reason': 'turn_eos',                 # EOS_STOP_REASONS 白名单
                    'observation_complete': True,             # 与 turn_eos 一致
                    'observation_end_ms': decisions[stop_unit]['decision_time_ms'],   # == times[stop_unit]
                    'decisions': decisions,
                },
            }

            context = {
                'unit_ms': unit_ms,
                'shared_prefix_end_ms': shared_prefix_units * unit_ms,
                'stream_event_start_ms': shared_prefix_units * unit_ms,   # scheme01 两值同源
                'event_window_offset_ms': 0.0,                            # scheme01 恒 = 0
                'scheme01': envelope,
            }

            # ---- events：与 decisions 逐条对齐（防伪校验）----
            events = [{
                'kind': d['kind'],
                'text': d['text'],
                'token_ids': list(d['token_ids']),
                'epoch': 0,
                'turn_eos': d['turn_eos'],
                'flush_tts': False,
                # audit 13 键补齐（服务端可能读；b02 不读 ≠ 服务端不读）
                'audit': {'unit_index': d['unit_index'], 'start_ms': 0.0, 'valid_samples': 0,
                          'padding_samples': 0, 'audio_rows': 0, 'video_frame_times': [],
                          'prompt_tokens': 0, 'context_prompt_tokens': 0,
                          'context_reserved': 0, 'encoder_seconds': 0.0,
                          'forced': False, 'kv_cache_hit': False, 'kv_cache_bytes': 0},
            } for d in decisions]

            # ---- actions：首响见证（onset 处 SPEAK + loss_mask/sampled/非 greedy）----
            actions = [{
                'policy': 'huanyu_native_two_pass_v1',
                'session_id': 'mock_session',
                'unit_index': u,
                'step': 0,
                'sampled': True,
                'greedy': False,
                'trainable': True,
                'loss_mask': True,
                'token_id': speak_token_id if u == onset_unit else 1234,
                'raw_token_id': speak_token_id if u == onset_unit else 1234,
                'position': u,
                'recent_before': [],
                'ended_before': False,
                'penalize_control_tokens': False,
                'logprob': 0.0,
                'teacher_forced': False,
                'native_probability': 1.0,
            } for u in range(shared_prefix_units, stop_unit + 1)]

            return replace(
                sample,
                sample_id=sample_id,
                member=member,
                group_size=group_size,
                policy_version=policy_version,
                gt=copy.deepcopy(ground_truth),
                events=events,
                actions=actions,
                context=context,
            )

        async def run_single(self, data: DataProto) -> dict:
            t_start_all = time.time()
            meta_info = data.meta_info
            qa = meta_info.get("qa") or {}
            reply_meta = meta_info.get("reply_meta") or {}
            global_steps = meta_info.get("global_steps")

            meta=reply_meta[0]
            unit_ms=meta.get('unit_ms',960)
            shared=meta.get('shared_prefix_units')
            event_start=meta.get('prefix_input_units')
            context={} if shared is None or event_start is None else {
                'unit_ms':unit_ms,'shared_prefix_end_ms':shared*unit_ms,
                'stream_event_start_ms':event_start*unit_ms,
                'event_window_offset_ms':(event_start-shared)*unit_ms}
            if meta.get('scheme01') is not None:
                context['scheme01'] = meta['scheme01']
            sample = RewardInput(
                sample_id=meta.get("sample_id") or "",
                member=int(meta.get("member", 0)),
                group_size=int(meta.get("group_size", 1)),
                policy_version=int(meta.get("policy_version", 0)),
                gt=qa or {},
                events=meta.get("events") or [],
                actions=meta.get("actions") or [],
                context=context,
            )

            # TODO: remove after input data is ready
            # sample = self._mock_reward_sample(sample)

            from verl_omni_ext.reward.duplex_audio.reward_availability import ScoringUnavailable, missing_diagnostics
            from verl_omni_ext.reward.duplex_audio.scheme01_reward import RewardUnavailable
            try:
                if sample.sample_id == getattr(self, 'debug_missing_reward_sample', None) and sample.member in (0, 1):
                    raise ScoringUnavailable('[Reward] debug_injected_score_unavailable')
                output = await asyncio.to_thread(self.compute_score, sample, self.score_http_config)
            except (ScoringUnavailable, RewardUnavailable) as exc:
                # RewardUnavailable（validated_context 的不合规判定：抢话/早停/
                # 观测不完整）按缺评处理而非崩溃轨迹——missing_reward_mask 掩码。
                # missing_diagnostics 读 reason/request_id（RewardUnavailable 没有）：统一包装。
                if not isinstance(exc, ScoringUnavailable):
                    exc = ScoringUnavailable(str(exc))
                logger.warning("[Reward] duplex_audio_reward global_step=%s unavailable: %s", global_steps, exc)
                if not getattr(self, 'missing_reward_mask', False): raise
                # VeRL requires a numeric transport tensor. This carrier is never
                # a reward: Trainer excludes it before normalization, loss and metrics.
                return {'reward_score': 0., 'reward_extra_info': {
                    'diagnostics': missing_diagnostics(sample, exc),
                    'used_for_training': 'masked_missing_reward'}}

            logger.info(
                "[Reward] duplex_audio_reward global_step=%s score=%s elapsed=%.3fs judgment=%s",
                global_steps, output.reward, time.time() - t_start_all,
                json.dumps(output.diagnostics.get("judgment"), ensure_ascii=False)[:400],
            )
            return {"reward_score": float(output.reward),
                    "reward_extra_info": {"diagnostics": output.diagnostics,
                                          "used_for_training": "reward_only"}}
