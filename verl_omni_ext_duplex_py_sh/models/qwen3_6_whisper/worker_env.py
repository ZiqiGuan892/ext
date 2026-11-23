"""把「只有 worker 看得见」的调试开关收敛掉（本包自己的环境契约）。

问题
----
``MINICPMO_DISABLE_IMAGE_EXPAND`` 决定的是**本包的对齐设计本身**：置 1 表示回到
修复前形态（prompt 里只留 1 个 ``<|image_pad|>``，展开交给引擎），置 0 表示走
主路径（文本层展开到 N 个 pad，见 ``geometry.render_expanded_image_placeholder``）。

而 worker 进程的 env 来自 **raylet**，raylet 又是 ``ray start`` fork 出来的
（见本仓库 ``env_export.sh`` 顶部那段注释）。这意味着：

* driver 侧怎么 export / unset 都**不影响 worker**；
* 这个开关的实际状态只由「集群启动脚本」决定，跑训练的人看不见。

run 脚本为此专门打印了一行 ``[env] MINICPMO_DISABLE_IMAGE_EXPAND=<unset>``
（``run_qwen36_whisper_gspo_npu.sh`` 的开关回声），它证明的恰恰是这件事：
driver 打印 ``<unset>``，worker 里却是 ``1``。

后果（2026-10-10 21:19 那轮实测）
--------------------------------
平台在 20:44 重启集群时 ``env_export.sh`` 里带着这一行，于是每个 worker 都
拿它当默认值。结果是：

* 3 个图像样本 × 4 条 rollout **全部**在 ``_assert_bounds_agree`` 抛
  ``bound mismatch: image span #0 is 1 tokens but image_grid_thw [1,26,74]
  expands to 481 vision tokens``（该轮 12/12，``[train-bounds]`` 12 行全是
  ``unexpanded(pads=1 vs=1 ve=1)``，``Error in _run_prompt`` 12 次）；
* 每条 rollout 都在 ``_compute_score`` 阶段被丢弃，兜底展开
  （``_expand_output_prompt_ids``）永远跑不到 —— 正是 ``mm_inputs._ids_for_bounds``
  docstring 里描述的那个 bug 形态；
* 模型侧只看到 1 个 pad，图像样本的复读/幻觉有个现成的解释。

这不是「切换设计」，是「静默关掉图像」。按 CLAUDE.md「静默失败比崩溃贵」，
这里把它显式化：worker 里看到 1 就**按未设置处理**并响亮打印一行。

真要跑「修复前形态」那张对照实验，必须**同时**设
``MINICPMO_LEGACY_IMAGE_SPAN_ACK=1``（显式确认）。两个开关缺一不可，
这样任何一处遗留的调试值都不会悄悄改变训练看到的序列。
"""

import os

from .geometry import _DISABLE_ENV

# 显式确认开关。只有它也在 worker env 里时，_DISABLE_ENV 才被尊重。
_ACK_ENV = "MINICPMO_LEGACY_IMAGE_SPAN_ACK"

# 每个进程只打一次（L2/L1 生效证据的惯例：第一行必看，之后不刷屏）。
_REPORTED = []


def reconcile_worker_env():
    """收敛 ``MINICPMO_DISABLE_IMAGE_EXPAND``，返回最终生效的状态。

    Returns:
        "unset"     —— 开关本来就没设（正常路径，静默）；
        "ignored"   —— 设了 1 但被本函数撤销（响亮）；
        "legacy"    —— 设了 1 且有 ``_ACK_ENV`` 确认，按修复前形态跑（响亮）。
    """
    raw = os.environ.get(_DISABLE_ENV, "0")
    acked = os.environ.get(_ACK_ENV, "0") == "1"

    if raw != "1":
        return "unset"

    if acked:
        state = "legacy"
    else:
        os.environ.pop(_DISABLE_ENV, None)
        state = "ignored"

    if not _REPORTED:
        _REPORTED.append(1)
        if state == "legacy":
            print(
                f"[qwen36-whisper] {_DISABLE_ENV}=1 **且** {_ACK_ENV}=1：按修复前形态跑"
                "（图像 span 只有 1 个 pad，展开交给引擎）。这是对照实验路径 —— "
                "图像样本会走 _assert_bounds_agree 的 fail-fast，除刻意的对照外不要用。",
                flush=True,
            )
        else:
            print(
                f"[qwen36-whisper] {_DISABLE_ENV}=1 出现在 **worker env**（来自 raylet，"
                "即集群启动脚本，不是 driver / run 脚本），已按未设置处理：继续走文本层展开。"
                "留着它的后果是每个图像样本都在 _assert_bounds_agree 抛 bound mismatch "
                "（2026-10-10 21:19 那轮 12/12），整条 rollout 被丢、模型只看到 1 个 pad。"
                f"要真正切回修复前形态：{_ACK_ENV}=1 一起设（并且知道代价）。"
                "本行每进程只打一次",
                flush=True,
            )
    return state
