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
"""「对齐兜底」的响亮化 / fail-fast 开关。

本包里有两条兜底会在**不抛异常**的前提下改变模型看到的序列：

  1. ``apply_mrope_text_len_fix_patch``（``__init__.py``）：``text_len`` 为负时把
     **整段**序列的位置编码从 mrope 的 (t, h, w) 三分量换成 flat 1D。位置信息整段
     错位，模型无法正确 attend —— 复读的典型成因。
  2. ``patch_vllm_merge_multimodal_embeddings``（``__init__.py``）：视觉/音频特征数
     与占位符数不等时，取**最后 N 个**占位符位置塞特征，造成图文整体平移。

两条的共同点是失效形态：RL 里不是崩，而是「数字慢慢不对」。按项目铁律
（静默失败比崩溃贵），这里默认 fail-fast —— 一经触发就 raise，把问题炸在看得见
的地方；需要跑完一整轮取证时置 ``MINICPMO_MM_ALIGN_STRICT=0``，此时改为每次触发
都响亮打印 + 计数，并沿用旧的兜底行为。

本模块只依赖 stdlib，可以被 CPU 单测按源文件直接加载（与 ``geometry.py`` 同），
所以补丁本体不必为了可测性去绕开 ``__init__.py`` 的重型导入。
"""
import os

# 1 = 兜底触发即 raise（默认）；0 = 只打印 + 计数，沿用旧的兜底行为。
_ALIGN_STRICT_ENV = "MINICPMO_MM_ALIGN_STRICT"

# tag -> 本进程内的触发次数。打印里带上它，方便在几十个 worker 的日志里横向比较
# 「哪条兜底在触发、各触发了几次」。
_ALIGN_FALLBACK_HITS: dict = {}


def align_strict() -> bool:
    """默认 True：兜底一经触发就 raise。"""
    return os.environ.get(_ALIGN_STRICT_ENV, "1") == "1"


def align_fallback_hits() -> dict:
    """本进程每条兜底的触发计数（排障与测试用）。"""
    return dict(_ALIGN_FALLBACK_HITS)


def report_align_fallback(tag: str, detail: str) -> None:
    """登记并响亮播报一条「静默对齐兜底」；strict 下直接 raise。

    ``tag`` 是兜底的稳定标识（别把会变的数字编进去，否则计数失去意义），
    ``detail`` 是定位根因真正需要的信息（长度、偏移、原始异常文本）。
    """
    hits = _ALIGN_FALLBACK_HITS.get(tag, 0) + 1
    _ALIGN_FALLBACK_HITS[tag] = hits
    msg = f"[verl-omni] ALIGN-FALLBACK {tag} #{hits} pid={os.getpid()}: {detail}"
    # 刻意用 print 而非 logger：vLLM-driver rank 上 logger 会被 Ray 吞掉
    # （同 minicpmo_5_0/forward.py 里 apm unshard 打印的取舍）。
    print(msg, flush=True)
    if align_strict():
        raise RuntimeError(
            f"{msg}\n"
            f"这条兜底会静默改变模型看到的序列，而它的失效形态是「数字慢慢不对」而不是崩，"
            f"所以 {_ALIGN_STRICT_ENV} 默认为 1（fail-fast）。\n"
            f"要跑完一整轮取证：export {_ALIGN_STRICT_ENV}=0，届时只打印 + 计数。"
        )
