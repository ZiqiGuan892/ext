# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from:
# https://huggingface.co/openbmb/MiniCPM-o-4_5/blob/main/modeling_minicpmo.py
#
# Copyright 2025 The OpenBMB Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Iterable
from functools import cached_property

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.utils import init_vllm_registered_model, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.metadata import SamplingMetadata

from vllm_omni.model_executor.models.minicpmo_5_0.duplex_stage0 import (
    MiniCPMO50DuplexStage0Mixin,
)
from vllm_omni.model_executor.models.minicpmo_5_0.minicpmo_5_0_omni_llm import (
    MiniCPMO50OmniLLMDummyInputsBuilder,
    MiniCPMO50OmniLLMMultiModalProcessor,
    MiniCPMO50OmniLLMProcessingInfo,
    MiniCPMOConfig,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.utils import add_prefix_to_loaded_weights

logger = init_logger(__name__)


def _minicpmo50_gdn_text_config(vllm_config: VllmConfig):
    """Resolve the Qwen3.5/GDN text config used for mamba state sizing.

    Stage-1 talker uses ``hf_config_name=tts_config``, whose text config has no
    ``linear_*`` fields. Fall back to the top-level MiniCPMO config in that case.
    """
    hf_text = vllm_config.model_config.hf_text_config
    if hasattr(hf_text, "linear_num_key_heads"):
        return hf_text
    hf_config = vllm_config.model_config.hf_config
    if hasattr(hf_config, "linear_num_key_heads"):
        return hf_config
    return hf_text


def _minicpmo50_is_tts_stage(vllm_config: VllmConfig) -> bool:
    """Talker stage has no GDN/mamba layers; only the thinker is hybrid."""
    return getattr(vllm_config.model_config, "model_stage", None) == "tts"


@MULTIMODAL_REGISTRY.register_processor(
    MiniCPMO50OmniLLMMultiModalProcessor,
    info=MiniCPMO50OmniLLMProcessingInfo,
    dummy_inputs=MiniCPMO50OmniLLMDummyInputsBuilder,
)
class MiniCPMO50OmniForConditionalGeneration(
    nn.Module,
    MiniCPMO50DuplexStage0Mixin,
    SupportsMultiModal,
    SupportsPP,
    SupportsMRoPE,
    HasInnerState,
    IsHybrid,
):
    """MiniCPM-o 5.0 Omni model for conditional generation.

    Three-stage pipeline:
    - thinker (model_stage="llm"): image / video / audio encoders + UHD NaViT
      vision + the omni LLM that emits text + hidden states.
    - talker  (model_stage="tts"): a native vLLM autoregressive model over
      MiniCPMTTS that emits codec tokens only.
    - code2wav: batched Token2Wav vocoding, wired up as its own stage.

    The thinker embeds Qwen3.5 MoE + GDN hybrid attention, so this wrapper
    must expose ``IsHybrid`` / mamba state helpers for vLLM KV-cache sizing.
    Talker returns zero-sized mamba state so Ascend/GPU hybrid page-size
    alignment does not mix GDN SSM pages with TTS attention heads.
    """

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # Ascend's HybridAttentionMamba patch asserts
        #   attn_k_page * block_size == ssm_page_size
        # with no padding. Stage-1 overrides hf_text_config to tts_config
        # (12 KV heads, head_dim=64) while top-level MiniCPMO still reports
        # GDN layer_types, so is_hybrid stays True. Returning real GDN SSM
        # shapes here makes that assert fail. Zero page size skips alignment.
        if _minicpmo50_is_tts_stage(vllm_config):
            return ((0,), (0,))

        parallel_config = vllm_config.parallel_config
        hf_config = _minicpmo50_gdn_text_config(vllm_config)
        tp_size = parallel_config.tensor_parallel_size
        num_spec = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "(<image>./</image>)"
        if modality.startswith("video"):
            return "(<video>./</video>)"
        if modality.startswith("audio"):
            return "(<audio>./</audio>)"
        raise ValueError("Only image, video or audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.have_multimodal_outputs = True
        config: MiniCPMOConfig = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config
        # keep vllm_config for later submodule init
        self.vllm_config = vllm_config

        # Store configs
        self.config = config
        self.multimodal_config = multimodal_config

        self.model_stage = vllm_config.model_config.model_stage

        if self.model_stage == "llm":
            # Initialize thinker model (image preprocessing + vision encoder + 3D resampler)
            self.thinker = init_vllm_registered_model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "thinker"),
                hf_config=config,
                # Registry key — must match the entries declared in
                # vllm_omni/model_executor/models/registry.py::_OMNI_MODELS.
                architectures=["MiniCPMO50OmniLLMForConditionalGeneration"],
            )
            self.model = self.thinker
            self.talker = None

        elif self.model_stage == "tts":
            self.thinker = None
            # Initialize talker model — runs MiniCPMTTS + the in-process
            # Token2Wav vocoder and emits the final audio waveform directly.
            self.talker = init_vllm_registered_model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "talker"),
                hf_config=config,
                # Registry key — must match the entries declared in
                # vllm_omni/model_executor/models/registry.py::_OMNI_MODELS.
                architectures=["MiniCPMO50OmniTTSForConditionalGeneration"],
            )
            # Initialize multimodal components if needed
            if hasattr(self.talker, "init_multi_modal"):
                self.talker.init_multi_modal(config)
            self.model = self.talker

        else:
            raise ValueError(f"Invalid model stage: {self.model_stage}. Must be one of: 'llm', 'tts'")

        # Set up intermediate tensors
        self.make_empty_intermediate_tensors = (
            (self.thinker.make_empty_intermediate_tensors)
            if self.model_stage == "llm" and self.thinker is not None
            else self.talker.make_empty_intermediate_tensors
            if self.talker is not None
            else lambda: None
        )

        self._language_model_names = ["model"]
        self.prefer_model_sampler = self.model_stage in {"llm", "tts"}
        # The Talker turns the tts_token_ids/tts_hidden_states handoff into its
        # conditioning embeddings and initializes request-local codec state; the
        # Thinker needs the same hook to build duplex append embeddings.
        self.has_preprocess = self.model_stage in {"llm", "tts"}

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        if self.model_stage == "tts":
            return self.talker.preprocess(input_ids=input_ids, input_embeds=input_embeds, **kwargs)
        duplex = self.duplex_preprocess(input_ids=input_ids, input_embeds=input_embeds, **kwargs)
        if duplex is not None:
            return duplex
        embeds = input_embeds if input_embeds is not None else self.get_input_embeddings(input_ids)
        return input_ids, embeds, {}

    def make_omni_output(self, model_outputs, **kwargs):
        if self.model_stage != "tts":
            return model_outputs
        return self.talker.make_omni_output(model_outputs, **kwargs)

    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        handler = getattr(self.model, "on_requests_finished", None)
        if handler is not None:
            handler(finished_req_ids)

    @cached_property
    def sampler(self):
        if hasattr(self.model, "sampler"):
            return self.model.sampler
        from vllm.v1.sample.sampler import Sampler

        return Sampler()

    # -------------------- Device utilities --------------------
    @staticmethod
    def _module_device(module: nn.Module) -> torch.device:
        try:
            return next(module.parameters()).device
        except StopIteration:
            # No parameters; fall back to buffers or cpu
            for _, buf in module.named_buffers(recurse=True):
                return buf.device
            return torch.device("cpu")

    def move_submodules_to_devices(
        self,
        *,
        thinker_device: str | torch.device | None = None,
        talker_device: str | torch.device | None = None,
    ) -> None:
        """Optionally move thinker / talker to different devices.

        Example:
            model.move_submodules_to_devices(
                thinker_device='cuda:0',
                talker_device='cuda:1',
            )
        """
        if thinker_device is not None and self.thinker is not None:
            self.thinker.to(thinker_device)
        if talker_device is not None and self.talker is not None:
            self.talker.to(talker_device)

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
    ) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids, multimodal_embeddings)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        *,
        is_multimodal=None,
    ) -> torch.Tensor:
        if self.model_stage == "tts":
            return self.get_input_embeddings(input_ids)
        return super().embed_input_ids(input_ids, multimodal_embeddings, is_multimodal=is_multimodal)

    def get_multimodal_embeddings(self, **kwargs):
        # Delegate to the active stage submodule when it implements MM encoding.
        mm_fn = getattr(self.model, "get_multimodal_embeddings", None)
        if mm_fn is not None:
            return mm_fn(**kwargs)
        return []

    def embed_multimodal(self, **kwargs: object):
        """vLLM V1 encoder profiling calls this; the inherited Protocol stub returns None."""
        return self.get_multimodal_embeddings(**kwargs)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, int]:
        if self.model_stage == "tts":
            seq_len = len(input_tokens)
            positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(3, -1)
            return positions, 0
        return self.model.get_mrope_input_positions(
            input_tokens,
            mm_features or [],
            **kwargs,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        sampling_metadata: SamplingMetadata | None = None,
        logits_index: int | None = None,
        sampler=None,
        additional_information: dict[str, object] | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | OmniOutput:
        """
        Forward pass for MiniCPM-o Omni model.

        Workflow:
        1) Thinker (model_stage="llm"): Image / video / audio encoders +
           3D resampler + omni LLM → text + hidden states.
        2) Talker (model_stage="tts"): MiniCPMTTS + the in-process
           Token2Wav vocoder → audio waveform (final pipeline output).
        """
        if self.model_stage == "llm":
            # Normalize to batched inputs if caller provides 1D/2D unbatched tensors.
            # Track the fake batch dim *per tensor*: a shared flag is wrong when
            # MM embeds are (T, H) (need unsqueeze) while M-RoPE positions are
            # already (3, T). Using one ``added_batch_dim`` then doing
            # ``positions[0]`` collapses M-RoPE to a single axis and silently
            # breaks image/video (text looks fine because the 3 rows match).
            # TODO: Remove this hack when NPU supports batched inputs properly
            batched_input_ids = False
            batched_positions = False
            batched_inputs_embeds = False
            if input_ids is not None and input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
                batched_input_ids = True
            if positions is not None and positions.ndim == 1:
                positions = positions.unsqueeze(0)
                batched_positions = True
            if inputs_embeds is not None and inputs_embeds.ndim == 2:
                inputs_embeds = inputs_embeds.unsqueeze(0)
                batched_inputs_embeds = True
            thinker_dev = self._module_device(self.thinker)

            # if input_ids is None, set it to a zero tensor
            if input_ids is None:
                input_ids = torch.zeros(inputs_embeds.shape[1], dtype=torch.long, device=thinker_dev).unsqueeze(0)
                batched_input_ids = True

            # Ensure inputs on thinker's device
            if input_ids is not None and input_ids.device != thinker_dev:
                input_ids = input_ids.to(thinker_dev)
            if positions is not None and positions.device != thinker_dev:
                positions = positions.to(thinker_dev)
            if inputs_embeds is not None and inputs_embeds.device != thinker_dev:
                inputs_embeds = inputs_embeds.to(thinker_dev)

            # Strip only the fake batch dim we added on each tensor.
            thinker_input_ids = input_ids[0] if input_ids is not None and batched_input_ids else input_ids
            thinker_positions = positions[0] if positions is not None and batched_positions else positions
            thinker_inputs_embeds = (
                inputs_embeds[0] if inputs_embeds is not None and batched_inputs_embeds else inputs_embeds
            )

            # Run thinker
            thinker_output = self.thinker(
                input_ids=thinker_input_ids,
                positions=thinker_positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=thinker_inputs_embeds,
                **kwargs,
            )

            if isinstance(thinker_output, tuple):
                embeds, text_hidden_states = thinker_output
            else:
                text_hidden_states = thinker_output

            # Prefill/decode paths that went through the fake-batch embeds path
            # return a leading batch dim of 1; squeeze it back for latent handoff.
            if batched_inputs_embeds and text_hidden_states is not None and text_hidden_states.ndim >= 3:
                text_hidden_states = text_hidden_states.squeeze(0)

            # Return hidden states with latent in multimodal_outputs for stage_input_processors
            multimodal_outputs: dict[str, object] = {"latent": text_hidden_states}
            self._attach_duplex_metadata(
                multimodal_outputs,
                kwargs.get("runtime_additional_information"),
                device=text_hidden_states.device,
            )
            return OmniOutput(
                text_hidden_states=text_hidden_states,
                multimodal_outputs=multimodal_outputs,
            )

        # Talker stage: a native vLLM autoregressive model over the Talker's
        # own Llama backbone. It returns raw hidden states; make_omni_output
        # turns them into this step's codec-token deltas, which the async-chunk
        # stage bridge windows and forwards to Stage 2 (Code2Wav). Vocoding no
        # longer happens inline here, so a single batched forward covers every
        # scheduled request instead of one blocking pass per request.
        if self.model_stage == "tts":
            return self.talker(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        raise ValueError(f"Unsupported model stage: {self.model_stage}")

    @staticmethod
    def _attach_duplex_metadata(
        multimodal_outputs: dict[str, object],
        runtime_info: object,
        *,
        device: torch.device,
    ) -> None:
        """Publish the duplex data-plane prompt and special token ids.

        ``duplex_preprocess`` records the resumable prompt snapshot and the
        tokenizer-derived special token ids per request. Without them the
        Thinker-to-Talker bridge cannot recognize a native duplex handoff, so
        it falls back to the plain-chat ``<|tts_bos|>`` scan, produces no
        condition, and the Talker rejects the empty handoff.
        """
        if not isinstance(runtime_info, list) or not runtime_info:
            return
        duplex_rows = [
            duplex_info if isinstance(duplex_info, dict) else {}
            for duplex_info in (
                req_info.get("duplex") if isinstance(req_info, dict) else None for req_info in runtime_info
            )
        ]

        # A per-handoff snapshot rather than a generated delta: keep it
        # row-local so output accumulation replaces the previous value instead
        # of concatenating variable-length prompts.
        prompt_rows = [
            list(prompt_token_ids) if isinstance(prompt_token_ids, list) else None
            for prompt_token_ids in (row.get("duplex_prompt_token_ids") for row in duplex_rows)
        ]
        if any(row is not None for row in prompt_rows):
            multimodal_outputs["duplex_prompt_token_ids"] = prompt_rows

        special_rows = [
            row["special_token_ids"] if isinstance(row.get("special_token_ids"), dict) else {} for row in duplex_rows
        ]
        special_keys = sorted(
            {
                key
                for row in special_rows
                for key, value in row.items()
                if isinstance(key, str) and isinstance(value, int) and value >= 0
            }
        )
        if not special_keys:
            return
        multimodal_outputs["meta"] = {
            key: [
                torch.tensor([int(row[key])], dtype=torch.long, device=device)
                if isinstance(row.get(key), int) and row[key] >= 0
                else None
                for row in special_rows
            ]
            for key in special_keys
        }

    def compute_logits(self, hidden_states: torch.Tensor | OmniOutput) -> torch.Tensor | None:
        # Handle OmniOutput type
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states

        # Use model for logits computation
        return self.model.compute_logits(hidden_states)

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput | None:
        native_duplex = self.duplex_sample(logits, sampling_metadata)
        if native_duplex is not None:
            return native_duplex
        if self.model_stage == "tts":
            # Only the Talker owns its sampling (a binary continue/stop
            # vocabulary). The Thinker has no model-level sampler, so returning
            # None hands the row back to the runner's standard sampler.
            return self.model.sample(logits, sampling_metadata)
        return None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights for the active stage of the omni model."""
        loaded_weights = set()
        thinker_weights = []
        talker_weights = []

        # MiniCPM-o checkpoint prefixes → stage mapping:
        #   thinker: vpm, vit_merger, resampler, llm, apm, audio_projection_layer
        #   talker:  tts (MiniCPMTTS); the Token2Wav vocoder weights load
        for k, v in weights:
            if k.startswith(("vpm.", "resampler.", "vit_merger.", "llm.", "apm.", "audio_projection_layer.")):
                thinker_weights.append((k, v))
            elif k.startswith("tts."):
                talker_weights.append((k, v))
            else:
                logger.warning("Unknown weight prefix: %s, skipping", k)

        # Load thinker weights
        if self.thinker is not None and thinker_weights:
            thinker_loaded = self.thinker.load_weights(thinker_weights)
            thinker_loaded = add_prefix_to_loaded_weights(thinker_loaded, "thinker")
            loaded_weights.update(thinker_loaded)

        # Load talker weights
        if self.talker is not None and talker_weights:
            talker_loaded = self.talker.load_weights(talker_weights)
            talker_loaded = add_prefix_to_loaded_weights(talker_loaded, "talker")
            loaded_weights.update(talker_loaded)

        return loaded_weights
