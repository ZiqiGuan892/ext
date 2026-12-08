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
import logging
import os
import inspect
from typing import Optional
import numpy as np
import time
from pathlib import Path
import json

from verl import DataProto
from verl_omni_ext.reward.duplex_audio.reward_plugin import RewardInput
from verl_omni_ext.reward.trajectory_dump import dump_trajectory, enrich_timeline, project_timeline, reply_meta_header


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


        async def run_single(self, data: DataProto) -> dict:
            t_start_all = time.time()
            meta_info = data.meta_info
            qa = meta_info.get("qa") or {}
            reply_meta = meta_info.get("reply_meta") or {}
            global_steps = meta_info.get("global_steps")

            _validate_raw = data.non_tensor_batch.get("_validate")
            validate = bool(np.asarray(_validate_raw).ravel()[0]) if _validate_raw is not None else False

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

            from verl_omni_ext.reward.duplex_audio.reward_availability import ScoringUnavailable, missing_diagnostics
            from verl_omni_ext.reward.duplex_audio.scheme01_reward import RewardUnavailable
            audit_onset = 'episode_offset_ms' in meta and os.environ.get('B800_PREFILL_ONSET_AUDIT') == '1'
            onset_unit = None
            try:
                if sample.sample_id == getattr(self, 'debug_missing_reward_sample', None) and sample.member in (0, 1):
                    raise ScoringUnavailable('[Reward] debug_injected_score_unavailable')
                output = await asyncio.to_thread(self.compute_score, sample, self.score_http_config)
            except (ScoringUnavailable, RewardUnavailable) as exc:
                if audit_onset:
                    onset_unit = getattr(exc, 'onset_unit', None)
                # RewardUnavailable（validated_context 的不合规判定：抢话/早停/
                # 观测不完整）按缺评处理而非崩溃轨迹——missing_reward_mask 掩码。
                # missing_diagnostics 读 reason/request_id（RewardUnavailable 没有）：统一包装。
                if not isinstance(exc, ScoringUnavailable):
                    exc = ScoringUnavailable(str(exc))
                logger.warning("[Reward] duplex_audio_reward global_step=%s unavailable: %s", global_steps, exc)
                if not getattr(self, 'missing_reward_mask', False): raise
                # VeRL requires a numeric transport tensor. This carrier is never
                # a reward: Trainer excludes it before normalization, loss and metrics.
                score = 0.0
                diagnostics = missing_diagnostics(sample, exc)
                usage = 'masked_missing_reward'
            else:
                score = float(output.reward)
                diagnostics = output.diagnostics
                if audit_onset and diagnostics.get('timing_status') == 'scored':
                    onset_unit = diagnostics['timing']['onset_unit']
                usage = 'reward_only'
                logger.info(
                    "[Reward] duplex_audio_reward global_step=%s score=%s elapsed=%.3fs validate=%s judgment=%s",
                    global_steps, score, time.time() - t_start_all, validate,
                    json.dumps(diagnostics.get("judgment"), ensure_ascii=False)[:400],
                )

            if audit_onset and (onset_unit is not None or
                                diagnostics.get('scoring_failure_reason') == '[Reward] No sampled window actions'):
                from verl_omni_ext.reward.duplex_audio.scheme01_b02 import onset_audit
                probe = onset_audit(sample, onset_unit)
                diagnostics = dict(diagnostics, onset_audit=probe)
                logger.info('[b800-onset] %s', json.dumps(probe, ensure_ascii=False))

            # VeRL forwards the final reward receipt to validation. Keep the labels
            # from the manifest even when the scorer could not return a reward.
            gt = context.get('scheme01', {}).get('ground_truth', {})
            evaluation = gt.get('evaluation')
            if evaluation:
                diagnostics = dict(diagnostics, validation_source=evaluation['source'],
                                   validation_stratum=evaluation['stratum'])
            identity = {"sample_id": sample.sample_id, "member": sample.member,
                        "group_size": sample.group_size, "policy_version": sample.policy_version}
            reply_meta_list = reply_meta if isinstance(reply_meta, list) else []
            source = gt.get("source")
            dump_trajectory(getattr(self, "config", None), {
                **reply_meta_header(reply_meta_list),
                "sample_id": sample.sample_id,
                "source_uid": source.get("uid") if isinstance(source, dict) else None,
                "member": sample.member,
                "global_steps": global_steps,
                "validate": validate,
                "timeline": project_timeline(enrich_timeline(meta_info.get("duplex_timeline"), reply_meta_list)),
                "reply_meta": reply_meta_list,
                "observed_until_t": meta_info.get("observed_until_t"),
                "reward_score": float(score),
                "diagnostics": diagnostics,
                "identity": identity,
            }, validate=validate)
            result = {"reward_score": score,
                      "reward_extra_info": {"diagnostics": diagnostics,
                                            "used_for_training": usage}}
            if validate:
                result["reward_extra_info"]["diagnostics"] = json.dumps(
                    result["reward_extra_info"]["diagnostics"], ensure_ascii=False, default=str)
            return result
