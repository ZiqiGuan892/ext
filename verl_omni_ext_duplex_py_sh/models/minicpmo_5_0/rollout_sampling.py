"""L2: 让 actor rollout 的采样闸（rp / frequency_penalty / presence_penalty）真的生效。

## 症状（真机证据，2026-10-10）

复读指纹：
  * ``genrm_dump_qwen36/sample_0001.json``：``repeat='关于'x446``；
  * ``qwen36_whisper_full.log`` 的 ``[rollout-diag]``：
    ``repeat='102307,5205'x188@135``。

同一个 prompt 的 n=4 条里，有的干净到能让 judge 判 1.0（sample_0002），有的从第
135 个 token 起塌进同一个 2-gram 再也出不来 —— 这是**采样塌陷**，不是模型不会答
（qwen36_whisper_full.log 里 actor 自己先写「好的，用户问"狂欢"是什么意思」，
说明音频里的问题它听懂了）。T=1.0 / top_p=0.95 / top_k=20 配
``repetition_penalty=1.0`` 正是最容易塌的组合；同一家族的 judge checkpoint
（Qwen3.5-35B-A3B）自己就在 ``generation_config.json`` 里写着 1.1。

## 为什么改配置改不动（静默失效，第一层）

``verl/workers/config/rollout.py:168`` 声明了 ``repetition_penalty`` 字段，但
agent loop 把它写死成 1.0，**两处**：

  * ``verl/experimental/agent_loop/agent_loop.py:594``
  * ``verl/trainer/ppo/v1/agent_loop_tq.py:68``

于是 ``actor_rollout_ref.rollout.repetition_penalty=1.05`` 这种 argv 写进去也不
生效，日志里没有任何一行提示你没生效 —— 改配置的人以为自己改到了。服务端那条
``--override_generation_config`` 也救不回来：请求级采样参数优先于它
（``vllm_async_server.py:1197`` 的 docstring 明说 "user can still override them
by passing kwargs in each request"），而 agent loop 恰恰是逐请求把 1.0 传下去的。

## 补丁做什么

在 agent-loop worker 的 ``_run_agent_loop`` 入口，把配置里的采样闸覆盖进
``sampling_params``。validation 走同一入口，一并覆盖（贪心 + rp 只会更少复读）。

## 为什么还要 ``frequency_penalty``（2026-10-10 23:3x 追加）

上面这条 rp 补丁上线后复读仍在。原因是 rp **本身压不住环**：vLLM 对「出现过的
token」统一除以 ``repetition_penalty``，出现 1 次和出现 477 次受的惩罚一模一样
（``_apply_repetition_penalty`` 只问「这个 token 出现过没有」）。于是 **2-gram
环** 在 rp=1.1 下照样转得下去 —— 环里每个 token 早就「出现过」了。真机两个指纹
都是这个形态：judge ``' an'x477``、actor ``'102307,5205'x188@135``。

压环要的是**累计**惩罚：``frequency_penalty`` 按 token 在本序列里出现的**次数**
线性扣 logits（``logits -= frequency_penalty * count``），那个被生成 477 次的
token 会被越扣越狠，环自然断掉。judge 侧早就有这个开关
（``GENRM_FREQUENCY_PENALTY``，默认 0.0 = 不动），**actor 侧此前没有这条路**：
上游 agent loop 的 ``sampling_params`` 只有
temperature / top_p / top_k / repetition_penalty / logprobs
（``agent_loop.py:590-596``，见本文件开头那两处写死点）。本补丁把它补上。

服务端接得住：``vllm_async_server.py:634`` 是 ``SamplingParams(max_tokens=...,
**sampling_params)``，而 ``frequency_penalty`` 是 vLLM ``SamplingParams`` 的
一等字段（本机已实测可构造）。万一某个部署的 SamplingParams 拒收，vLLM 会以
HTTP 400 明确报出来，不会静默 —— 与 ``include_stop_str_in_output`` 的降级同一条纪律。

## 两个 penalty 不能走 ``++actor_rollout_ref.rollout.frequency_penalty=…``
## （静默失效，第二层 —— 2026-10-10 23:40 修）

``frequency_penalty`` / ``presence_penalty`` **不是** ``RolloutConfig`` 的字段
（整个 ``verl/workers/config/rollout.py`` 里只有 ``repetition_penalty`` 一处），
所以那条 argv 会在 ``omega_conf_to_dataclass`` 里炸：

    OmegaConf.merge(OmegaConf.structured(RolloutConfig), cfg)
      → ConfigKeyError: Key 'frequency_penalty' not in 'RolloutConfig'

（本机用同一份 omegaconf 复现过，不是推测。）也就是说「字段没声明」这件事的后果
不是「读不到」，而是**整轮起不来**。所以这两个闸走一条**侧信道**：

    ++actor_rollout_ref.rollout.engine_kwargs.q36_sampling.frequency_penalty=0.5

为什么这条是安全的：``RolloutConfig.engine_kwargs`` 是 ``dict``（自由字典，
``rollout.py:137``），里面塞任何键都不会触发结构校验；而服务端只读
``self.config["engine_kwargs"][<引擎名>]``（``vllm_async_server.py:287``，
引擎名 = ``vllm_omni``），所以 ``q36_sampling`` 这一层**永远传不到引擎里**，
是个纯配置位。不加 ``q36_sampling`` 前缀而直接写在 ``engine_kwargs`` 顶层也一样
安全，但那样会和一个可能存在的引擎名重名，前缀划清边界。

## 补丁要打到**所有** actor 可能解析到的类上（静默失效，第三层）

2026-10-10 23:3x 那轮（run#10）把补丁打在
``verl.experimental.agent_loop.agent_loop.AgentLoopWorker`` 上，self-check 也报
``✓ L2 patches applied: [... 'rollout_repetition_penalty_from_config' ...]``，
但整轮 **一次都没打出** ``[rollout-sampling]`` 证据行 —— 补丁打上了，却没人调它。
原因见 ``minicpmo_5_0/mm_inputs.py`` 那段用真机换来的结论（run 15）：Ray 会把继承
来的方法**复制**到 backing class 上，actor 在哪个类上解析到方法「随 Ray 版本与
构造方式而变」，只打基类会静默落空。所以这里照它的做法：**基类 + 装饰类 +
Ray backing class 全打一遍**，共用同一个 pristine 原函数，重复打不会叠加包装。

同时把「有没有生效」做成**不可静默**的：每个进程在第一次 ``_run_agent_loop``
时必打一行 ``[rollout-sampling][diag]``，即使一个闸都没设也打（写明「无显式
knob，逐字节透传」）。看到 diag 行 = 补丁真的被调到了；看到注入行 = 闸真的进了
采样参数。两行都缺 = 补丁没被调到，这正是本轮之前的形态。

## 默认值

默认值全部等于上游写死的值（rp=1.0，两个 penalty=0.0）= 与上游逐字节相同的行为，
别的模型不受影响；只有启动脚本显式写 ``ROLLOUT_REPETITION_PENALTY`` 这类开关
才动采样分布。改采样分布这种事必须是「有人按着按钮」才发生。
"""
import functools
import os

from verl_omni_ext._patchkit import _record, idempotent_patch

# 每个进程只报一次的闸（和 processor.py 的 _warn_once 同思路：第一行必看，之后别刷屏）
_REPORTED = [False]      # diag 行（必打）
_REPORTED_EFFECT = [False]  # 生效行（真的注入了才打）

# 侧信道所在的那一层：``rollout.engine_kwargs.<它>``。见模块头「静默失效，第二层」。
SIDE_CHANNEL = "q36_sampling"

# ``(字段名, 上游写死的默认值, 合法下界)``。
#   * 顺序就是生效证据行里的顺序：``repetition_penalty`` 必须留在第一个，
#     启动脚本/驱动的既有 grep（``rollout-sampling. repetition_penalty=``）才继续命中。
#   * 下界用来挡「把 0 当成一个值」：``repetition_penalty=0`` 在采样器里是除零，
#     上游 cfg 万一填 0 必须当作「没设」，而不是「设成 0」。
_KNOBS = (
    ("repetition_penalty", 1.0, 0.0),
    ("frequency_penalty", 0.0, None),
    ("presence_penalty", 0.0, None),
)

# 幂等标志：打在 replacement 上。``idempotent_patch`` 自己那个打在**目标类**上，
# 只覆盖基类；这里的追加安装（装饰类 / Ray backing class）靠这个标志防重复包装。
_WRAPPED_FLAG = "_verl_omni_ext_rollout_sampling_wrapper"


def _side_channel_of(worker) -> tuple[dict, str]:
    """读侧信道 ``rollout.engine_kwargs.q36_sampling``，返回 ``(字典, 来源说明)``。

    两条路都试，都为的是「配置对象到 worker 里到底是 DictConfig 还是 dataclass」
    这件事随调用方而变：先 dataclass 的 ``engine_kwargs``（``AgentLoopWorker``
    里 ``omega_conf_to_dataclass`` 的产物），再退回原始的
    ``worker.config.actor_rollout_ref.rollout.engine_kwargs``（未经转换的 DictConfig）。
    两边都是自由字典，任何键都能活到 worker 里（见模块头第二层）。

    读不到 / 类型不对 / 抛异常 —— 一律当「没设」，**不猜**。
    """
    cfg = getattr(worker, "rollout_config", None)
    section = _section_of(getattr(cfg, "engine_kwargs", None))
    if section:
        return section, "engine_kwargs(dataclass)"

    raw_cfg = getattr(worker, "config", None)
    try:
        raw_rollout = raw_cfg.actor_rollout_ref.rollout if raw_cfg is not None else None
        section = _section_of(raw_rollout.get("engine_kwargs") if raw_rollout is not None else None)
    except Exception:
        section = None
    if section:
        return section, "engine_kwargs(原始 DictConfig)"
    return {}, "无侧信道"


def _section_of(engine_kwargs) -> dict:
    """从 ``engine_kwargs`` 里取 ``q36_sampling`` 那一层（不是 dict 就当没有）。"""
    if not isinstance(engine_kwargs, dict):
        return {}
    section = engine_kwargs.get(SIDE_CHANNEL)
    return section if isinstance(section, dict) else {}


def _coerce(raw, min_value):
    """把配置里的一个值变成「可以用」的 float；不可用返回 None（不猜、不设）。"""
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if min_value is not None and value <= min_value:
        return None      # repetition_penalty=0 会让采样器除零：当作没设
    return value


def _knobs_of(worker) -> tuple[dict, str]:
    """读 worker 的配置，只收**显式改过**的采样闸。返回 ``(要注入的闸, 观测说明)``。

    不读环境变量：Ray actor 的 env 继承自 raylet，驱动脚本里的 export 传不进来
    （genrm_verifier.py 里同一坑的注释写了这件事）。配置走 Hydra argv 才可靠，
    所以侧信道 + 声明字段两条路都从**配置对象**上读。

    读不到属性 / 读到 None / 读到垃圾 / 等于上游默认 —— 一律不收，退回逐字节透传。
    观测说明是**无条件**的（哪怕一个闸都没设），这样「补丁调到没有」这件事在日志
    里永远有答案，不会变成又一个静默失效。
    """
    cfg = getattr(worker, "rollout_config", None)
    side, side_src = _side_channel_of(worker)

    knobs: dict[str, float] = {}
    observed: list[str] = []
    for name, default, min_value in _KNOBS:
        raw = side.get(name)
        src = f"{side_src}.{name}"
        if raw is None and cfg is not None:
            raw = getattr(cfg, name, None)
            src = f"rollout_config.{name}"
        value = _coerce(raw, min_value)
        if value is None:
            if raw is not None:
                observed.append(f"{name}←{raw!r}不可用")
            continue
        # 用 ``←`` 而不是 ``=``：驱动脚本的主指标是
        # ``grep -c 'rollout-sampling.*<name>='``（只数**生效行**），diag 行里出现
        # ``name=`` 会把它数进去，于是「没生效」也会显示成「生效了」——
        # 度量口径静默失效，本仓已经栽过一次（见 QWEN36_周末诊断报告.md §四）。
        observed.append(f"{name}←{value}(来自{src})")
        if value != default:
            knobs[name] = value

    what = " ".join(observed) if observed else "一个闸都没设"
    return knobs, f"{what}; 侧信道={side or '{}'}({side_src})"


def _candidate_classes() -> list[tuple[str, object]]:
    """**每一个** agent-loop actor 可能在其上解析 ``_run_agent_loop`` 的类。

    见模块头「静默失效，第三层」：只打基类会在某些 Ray 版本/构造方式下静默落空
    （run#10 实测落空）。这里的做法与 ``minicpmo_5_0/mm_inputs.py`` 的
    ``_worker_class_candidates`` 一致（那份是本包自己的前车之鉴，不跨模块共用是
    因为两者打的方法、幂等标志约定都不同）。

    取不到某一个不是错误（进程里可能根本没 import 那条链），逐个报告即可。
    """
    out: list[tuple[str, object]] = []
    try:
        from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

        out.append(("AgentLoopWorker", AgentLoopWorker))
    except Exception:
        pass
    try:
        from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ

        out.append(("AgentLoopWorkerTQ", AgentLoopWorkerTQ))
        # Ray @ray.remote 把类包成 ActorClass，真正被实例化的是 backing class。
        modified = getattr(getattr(AgentLoopWorkerTQ, "__ray_metadata__", None), "modified_class", None)
        if modified is not None:
            out.append(("AgentLoopWorkerTQ.__ray_metadata__.modified_class", modified))
    except Exception:
        pass

    unique, seen = [], set()
    for label, cls in out:
        if id(cls) in seen:
            continue
        seen.add(id(cls))
        unique.append((label, cls))
    return unique


def _make_wrapper(original, install_log: list[str]):
    """包装 pristine 的 ``_run_agent_loop``；``install_log`` 只用于那行安装证据。"""

    @functools.wraps(original)
    async def _run_agent_loop(self, sampling_params, *args, **kwargs):
        knobs, observed = _knobs_of(self)
        if not _REPORTED[0]:
            _REPORTED[0] = True
            print(
                f"[rollout-sampling][diag] pid={os.getpid()} cls={type(self).__name__} "
                f"装了={install_log} 观测: {observed}"
                f" → {'注入 ' + str(knobs) if knobs else '无显式 knob，逐字节透传上游 (rp=1.0, penalties=0.0)'}",
                flush=True,
            )
        if knobs:
            if isinstance(sampling_params, dict):
                # 复制而不是原地改：上游把同一个 dict 传给 n 个并发的 agent loop
                # （agent_loop_tq.py 里每个 session 一份 copy），原地改会越界影响别人。
                sampling_params = {**sampling_params, **knobs}
                if not _REPORTED_EFFECT[0]:
                    _REPORTED_EFFECT[0] = True
                    shown = " ".join(f"{k}={v}" for k, v in knobs.items())
                    print(
                        f"[rollout-sampling] {shown} 已覆盖进 agent loop 的 sampling_params"
                        f"（上游把 rp 写死成 1.0、两个 penalty 写死成 0.0，"
                        f"RolloutConfig 里 rp 是死配置、两个 penalty 连字段都没有）；"
                        f"本行每进程只打一次",
                        flush=True,
                    )
            else:
                # 上游换了调用形态：knob 还在，但这份 sampling_params 不是 dict。
                # 这正是「补丁打上却什么也没发生」的形态，必须响。
                print(
                    f"[rollout-sampling][WARN] 配置里有采样闸 {knobs}，但 sampling_params 是 "
                    f"{type(sampling_params).__name__} 而不是 dict → **没有注入**，本进程的"
                    f"采样分布仍是上游默认。查上游 _run_agent_loop 签名是否变了。",
                    flush=True,
                )
        return await original(self, sampling_params, *args, **kwargs)

    return _run_agent_loop


@idempotent_patch(
    name="rollout_repetition_penalty_from_config",
    target_module="verl.experimental.agent_loop.agent_loop",
    target_attr="AgentLoopWorker",
    fingerprint="verl>=0.5",
    expected_signature="_run_agent_loop",
    probe_signature=True,
)
def _patch_agent_loop_repetition_penalty(original, __patch_signature__=None):
    """把采样闸注入 ``_run_agent_loop``，并装到**所有**候选类上。

    ``original`` 是未绑定的原方法（``expected_signature`` 形态），所以包装函数
    的第一个形参必须是 ``self``。TQ 变体用 ``trajectory=`` 关键字调用，非 TQ 用
    位置参数调用，``*args/**kwargs`` 两者都接得住。

    返回值必须是 replacement：``idempotent_patch`` 会把它 ``setattr`` 回
    ``AgentLoopWorker._run_agent_loop``（也就是候选类里的第一个）。追加安装的那几个
    类共用**同一个** replacement，所以任何解析路径都只包一层。
    """
    _ = __patch_signature__  # 签名漂移时可在此分支适配

    install_log: list[str] = []
    wrapper = _make_wrapper(original, install_log)

    for label, cls in _candidate_classes():
        if cls.__dict__.get("_run_agent_loop") is wrapper:
            install_log.append(f"{label}=已装")
            continue
        try:
            setattr(cls, "_run_agent_loop", wrapper)
            setattr(cls, _WRAPPED_FLAG, True)
        except Exception as exc:  # noqa: BLE001 —— 某个类打不上不许拖死其它类
            install_log.append(f"{label}=FAILED({type(exc).__name__})")
            continue
        install_log.append(label)

    # 安装证据：一行说清「装到了哪几个类上」。run#10 的教训是「self-check 报
    # applied、真机一次没调到」，所以这里必须能回答「到底装在谁身上」。
    print(f"[rollout-sampling] 采样闸补丁已安装到: {install_log}", flush=True)
    # 有一个类打不上就登记为未打上（strict 模式会 fail-fast），别让它静默降级。
    failed = [x for x in install_log if "FAILED" in x]
    if failed:
        return _record(
            "rollout_repetition_penalty_from_config",
            "verl.experimental.agent_loop.agent_loop.AgentLoopWorker._run_agent_loop",
            "verl>=0.5",
            False,
            reason=f"安装失败的类: {failed}",
        )
    return wrapper
