# Copyright (c) 2026, MiniCPM-O migration (data-audio agent).
"""torchaudio 惰性代理（方案 C：绕开 torchaudio）。

背景（详见 docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md）：
真实训练用 msadapter（MindSpore）冒充 torch，而 `import torchaudio` 在**模块导入期**
就会去加载 C++ 原生库 libtorchaudio（`torch.ops.load_library`），msadapter 的该函数
直接 `raise ImportError('not support import any ops for now.')` → 音频管线 import 即崩。

但实测：整条**热路径**只用到 torchaudio 的一个功能（TTS 的 24kHz/100 维梅尔频谱），
且该功能是纯 Python（只调 torch.stft），不需要那个 C++ 库。该梅尔已用 numpy/librosa
重写（见 `multimodal_common/dataset/audio/data_processors.py::MelSpectrogramFeatures`）。

剩下那些 torchaudio 用法（load/save/info/resample/sox_effects/forced_align）都**不在
热路径**上。本模块提供一个惰性代理：模块顶层 `import torchaudio` 换成
`from minicpmo_lazy_torchaudio import torchaudio`，**import 期不做任何事**，只有真正
访问属性（即真的要用 torchaudio 功能）时才去 import 真库并抛出清晰错误。

效果：
  - import 音频管线不再崩（阻塞解除）；
  - 非热路径的 torchaudio 功能保持「调用才报错」，不静默改变数据处理语义。
"""

from __future__ import annotations


class _LazyTorchaudio:
    """按需导入 torchaudio 的代理对象（import 期零副作用）。"""

    __slots__ = ("_mod",)

    def __init__(self):
        object.__setattr__(self, "_mod", None)

    def _resolve(self):
        mod = object.__getattribute__(self, "_mod")
        if mod is None:
            import importlib

            try:
                mod = importlib.import_module("torchaudio")
            except Exception as exc:  # msadapter 下必然走这里
                raise ImportError(
                    "torchaudio 在 msadapter(MindSpore) 环境下不可用："
                    f"{type(exc).__name__}: {exc}\n"
                    "MiniCPM-O 音频热路径已不依赖 torchaudio（TTS 梅尔改用 numpy/librosa，"
                    "音频读取/重采样用 librosa，APM 80-mel 用 WhisperFeatureExtractor）。\n"
                    "你正在调用的是**非热路径**的 torchaudio 功能"
                    "（load/save/info/resample/sox_effects/forced_align 之一）。"
                    "如确需该功能，请用 librosa/soundfile 等价替换，"
                    "详见 docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md（方案 C）。"
                ) from exc
            object.__setattr__(self, "_mod", mod)
        return mod

    def __getattr__(self, name):
        return getattr(self._resolve(), name)

    def __repr__(self):
        state = "loaded" if object.__getattribute__(self, "_mod") else "not-loaded"
        return f"<lazy torchaudio proxy ({state})>"


torchaudio = _LazyTorchaudio()

__all__ = ["torchaudio"]
