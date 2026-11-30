# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Server actor 侧 ARStrategy 的方法包装，打通 teacher hidden-states 通道。

- ``preprocess_input``：pop 请求级 opt-in ``return_hidden_states``，给 policy-stage
  ``SamplingParams.extra_args`` 打 ``RETURN_FLAG_KEY``。
- ``process_output``：从 ``CompletionOutput.multimodal_output`` 提取
  ``teacher_hidden_states`` 并入 ``extra_fields``。

OPD 运行（``VERL_OMNI_EXT_OPD_ENABLED=1``）时经 ``maybe_install_server_patch()``
在 worker 激活期统一安装（vllm server actor 也是 verl-omni Ray worker，教师/学生
server 均被覆盖）。幂等、fail-closed，非 OPD 运行零行为变化。
"""

import logging
import os

_ENABLED_ENV = "VERL_OMNI_EXT_OPD_ENABLED"
_applied = False

logger = logging.getLogger(__name__)


def _opd_preprocess_input(original, self, request, sampling_params, lora_request):
    """Wrapper for ARStrategy.preprocess_input (PR 块 b/c)."""
    opted_in = bool(isinstance(sampling_params, dict) and sampling_params.pop("return_hidden_states", False))
    prompt, params = original(self, request, sampling_params, lora_request)

    if opted_in:
        # Mirror the PR comment: carry the opt-in on the request's SamplingParams
        # so it survives the engine's per-step request bookkeeping; a prompt dict
        # ``model_intermediate_buffer`` entry gets overwritten by the engine's own
        # additional_information on the first scheduled step.
        from verl_omni_ext.features.opd.process_hidden_states import RETURN_FLAG_KEY

        policy_stage_params = params[self._policy_stage_index] if isinstance(params, list) else params
        extra_args = dict(policy_stage_params.extra_args or {})
        extra_args[RETURN_FLAG_KEY] = True
        policy_stage_params.extra_args = extra_args

    return prompt, params


def _opd_process_output(original, self, final_res, params, sampling_params):
    """Wrapper for ARStrategy.process_output (PR 块 d)."""
    output = original(self, final_res, params, sampling_params)
    if output is None or not hasattr(output, "extra_fields"):
        return output

    req_output = getattr(final_res, "request_output", None) or final_res
    from verl_omni_ext.features.opd.process_hidden_states import extract_hidden_states

    hidden = extract_hidden_states(req_output)
    if hidden is not None:
        extra_fields = dict(output.extra_fields or {})
        extra_fields["teacher_hidden_states"] = hidden
        output.extra_fields = extra_fields
    return output


def install_server_patch() -> bool:
    """Wrap ARStrategy.preprocess_input / process_output (idempotent, fail-closed)."""
    global _applied
    if _applied:
        return True

    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy import ARStrategy

    for method, wrapper in (
        ("preprocess_input", _opd_preprocess_input),
        ("process_output", _opd_process_output),
    ):
        original = getattr(ARStrategy, method, None)
        if original is None or not callable(original):
            raise RuntimeError(
                f"verl_omni ARStrategy.{method} not found; the pinned verl-omni version does not "
                "match the OPD server patch. Refusing to start the server without the "
                "teacher-hidden-states channel."
            )
        setattr(ARStrategy, method, _make_binder(method, wrapper, original))

    _applied = True
    logger.info("verl_omni ARStrategy server patch applied (preprocess_input/process_output)")
    return True


def _make_binder(method_name, wrapper, original):
    """Bind the wrapper to ``self`` at call time (class-attribute patch)."""

    def bound(self, *args, **kwargs):
        return wrapper(original, self, *args, **kwargs)

    bound.__name__ = f"_opd_wrapped_{method_name}"
    bound.__wrapped_original__ = original
    return bound


def maybe_install_server_patch() -> bool:
    """Install only in OPD runs; return whether the patch is active (idempotent)."""
    if os.environ.get(_ENABLED_ENV, "0") != "1":
        return False
    return install_server_patch()
