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
"""OpenAI SDK / vLLM 版本错位的兼容补丁。

本环境的 vLLM 从 ``openai.types.responses`` 导入 ``NamespaceTool``（Responses API
namespace tool，vLLM #47024），而离线环境 pin 的 OpenAI SDK 太旧、没有这个类型。
verl-omni 不用 namespace tool，所以把缺失类型别名到同族的 ``FunctionTool``：vLLM
``tool_parsers/utils.py`` 里的 ``isinstance`` 仍然能分派，其余功能 import 不受影响。

必须在任何 ``vllm`` / ``vllm_omni`` import 之前执行——``verl_omni_ext/__init__.py``
顶层已调用。OpenAI SDK 升级到带 ``NamespaceTool`` 后删掉本模块。
"""

try:
    from openai.types.responses import NamespaceTool  # noqa: F401
except ImportError:
    import openai.types.responses as _responses
    from openai.types.responses import FunctionTool

    NamespaceTool = FunctionTool
    _responses.NamespaceTool = NamespaceTool
