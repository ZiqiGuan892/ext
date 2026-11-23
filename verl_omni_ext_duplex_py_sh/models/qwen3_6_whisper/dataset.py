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
"""RL dataset for Qwen3.6-35B-A3B-whisper thinker training.

Reuse MiniCPM-o's media decoding and deterministic frames-as-images video
representation. Qwen3.6 image geometry, token expansion and position encoding
are supplied by this package. Audio keeps the checkpoint Processor contract.

The frames-as-images representation is distinct from the native Qwen3.6
temporal video processor. Rollout and training must use the same decoded
frames and image grids; do not assume the two video representations coincide.

Wiring
------
Set both keys; verl-omni's ``get_dataset_class`` delegates to upstream's
loader as soon as ``custom_cls.path`` is present::

    data.custom_cls.path=pkg://verl_omni_ext.models.qwen3_6_whisper.dataset
    data.custom_cls.name=Qwen36WhisperOmniRLHFDataset
"""

import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from verl.utils.dataset.rl_dataset import RLHFDataset

try:
    # transformers 4/5 的 ``apply_chat_template(tokenize=True)`` 返回类型不同
    # （list[int] vs BatchEncoding），上游用这个 helper 抹平。优先用它，保证
    # 与 ``rl_dataset.doc2len`` 同一个口径。
    from verl.utils.tokenizer.tokenizer import normalize_token_ids
except ImportError:  # 上游换过路径 / 老版本没有这个 helper

    def normalize_token_ids(tokenized_output):
        """``apply_chat_template(tokenize=True)`` 的输出 -> 扁平 ``list[int]``。

        与 ``verl/utils/tokenizer/tokenizer.py:normalize_token_ids`` 行为一致；
        放在这里只为「上游没这个 helper 时不要静默退回 len(BatchEncoding)=2」。
        """
        ids = tokenized_output
        if isinstance(ids, dict):
            ids = ids.get("input_ids", ids)
        elif hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if isinstance(ids, tuple):
            ids = list(ids)
        if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], (list, tuple)):
            ids = list(ids[0])
        return ids


# 直接复用 MiniCPM-o 5.0 的 dataset 类，因为 processor 与 video 处理路径完全相同
from verl_omni_ext.models.minicpmo_5_0.dataset import (
    MiniCPMOOmniRLHFDataset as _MiniCPMOOmniRLHFDataset,
    MiniCPMOThinkerRLHFDataset as _MiniCPMOThinkerRLHFDataset,
    _EmbedList,
    _attach_precomputed,
    _load_precomputed,
    _max_drop_ratio,
    _path_hash,
)
from verl_omni_ext.models.qwen3_6_whisper.geometry import vision_tokens_for_size

logger = logging.getLogger(__name__)

__all__ = ["Qwen36WhisperThinkerRLHFDataset", "Qwen36WhisperOmniRLHFDataset"]

# 媒体预算过滤（见 Qwen36WhisperOmniRLHFDataset.maybe_filter_out_long_prompts）。
# 变量名用 MINICPMO_ 前缀：Ray worker 的 env 白名单只放这个前缀（GENRM_ 同理），
# 换成 Q36_ 之类的名字在 worker 里读不到、过滤会静默按缺省值走。
_MM_BUDGET_ENV = "MINICPMO_MM_PROMPT_BUDGET"
_MM_FILTER_THREADS = int(os.environ.get("MINICPMO_MM_FILTER_THREADS", "32") or 32)
UNK_STR = "<unk>"
# 读不出尺寸/类型的兜底估值：宁可高估（丢掉这一行）也不要低估（rollout 才炸）。
_UNKNOWN_IMAGE_PADS = 8192
_UNKNOWN_AUDIO_PADS = 4096
_UNKNOWN_VIDEO_PADS = 65536


def _ensure_minicpm_tokenizer_attrs(processor) -> None:
    """给本 ckpt 的 Qwen tokenizer 补上 MiniCPM-o 的那套自定义属性（幂等）。

    ``MiniCPMOProcessor.get_audio_placeholder`` 写的是
    ``self.tokenizer.audio_start + "<unk>" * n + self.tokenizer.audio_end``，而本
    ckpt 的 tokenizer 是 ``Qwen2Tokenizer``（tokenizer_config.json: tokenizer_class
    Qwen2Tokenizer），没有这些属性 —— 训练侧因此每次都抛 AttributeError 再回退。
    引擎侧在 ``get_hf_processor()`` 里显式 setattr 补齐（vllm-omni
    ``minicpmo_5_0_omni_llm.py:3303-3316``），这里照搬同一套，**两边 special token
    字符串必须逐字相同**，否则训练侧的估算与引擎的展开会分叉。

    只 setattr，不删不改已有属性 —— 真换成 MiniCPM 原生 tokenizer 时它自带这些属性，
    这段就是 no-op。
    """
    tok = getattr(processor, "tokenizer", None)
    if tok is None or hasattr(tok, "audio_start"):
        return
    for attr, piece in (
        ("audio_start", "<|audio_start|>"),
        ("audio_end", "<|audio_end|>"),
        ("im_start", "<image>"),
        ("im_end", "</image>"),
        ("slice_start", "<slice>"),
        ("slice_end", "</slice>"),
        ("spk_start", "<|spk_bos|>"),
        ("spk_end", "<|spk_eos|>"),
    ):
        try:
            setattr(tok, attr, piece)
            setattr(tok, attr + "_id", tok.convert_tokens_to_ids(piece))
        except Exception as e:  # noqa: BLE001 - 补不上就让调用方回退到公式
            logger.debug("补 tokenizer.%s 失败（%r）", attr, e)


def _short(path) -> str:
    try:
        return os.path.basename(os.fspath(path))[:28]
    except Exception:  # noqa: BLE001
        return "?"


def _as_image(item):
    """content item -> PIL.Image（**只读头**：不 load()，不转 RGB）。"""
    from io import BytesIO

    from PIL import Image

    raw = item.get("image")
    if raw is None and item.get("bytes") is not None:
        return Image.open(BytesIO(item["bytes"]))
    if isinstance(raw, (str, os.PathLike)):
        return Image.open(os.fspath(raw))
    return raw  # 已经是 PIL.Image


def _image_pads_from_header(item) -> Optional[int]:
    try:
        img = _as_image(item)
        w, h = img.size
        return vision_tokens_for_size(h, w)
    except Exception:  # noqa: BLE001
        return None


def _audio_samples_from_header(item) -> Optional[int]:
    """音频总采样数：只读容器头，不解码。

    2026-10-14 修正：原来只有 ``sf.info(path)`` 一条路，而本数据集里 19344 条
    音频（``extra_info.raw_source='aqa_real'``，占全量 17.3%）的路径是
    ``…/xxx.zarr.zip::<uuid>`` —— soundfile 打不开这种串，抛 ``LibsndfileError``
    被这里吞掉返回 None，于是 ``_audio_pads`` 对**每一条 zarr 音频**都返回兜底值
    ``_UNKNOWN_AUDIO_PADS=4096``。实测一条真音频是 48640 采样 / 3.0s / 真实展开
    **30** 个 pad，4096 是它的 **136 倍**；而预算只有 3104（3072+32），
    4096 > 3104 ⇒ **所有音频行必然超预算、被静默丢掉**。

    兜底常量的注释写的是「宁可高估（丢掉这一行）也不要低估」，但兜底值本身
    大于预算，等于把「保守估计」退化成了「无条件丢弃」。这里补上 zarr 分支
    （与 ``minicpmo_5_0.dataset._load_zarr_audio`` 同一套容器约定），让兜底值
    回到它该有的位置：**真的读不出来时**才用。
    """
    from io import BytesIO

    raw = item.get("audio") or item.get("audio_url")
    try:
        import numpy as np
        import soundfile as sf

        if isinstance(raw, np.ndarray):
            return int(raw.shape[-1])
        if isinstance(raw, (bytes, bytearray)):
            return int(sf.info(BytesIO(bytes(raw))).frames)
        if isinstance(raw, (str, os.PathLike)):
            path = os.fspath(raw)
            if "::" in path:
                return _zarr_audio_samples(path)
            return int(sf.info(path).frames)
    except Exception:  # noqa: BLE001
        return None
    return None


def _zarr_audio_samples(zarr_path: str) -> Optional[int]:
    """``…/archive.zarr.zip::<member>`` -> 采样数。

    **只读 zarr 元数据**（成员 shape），不读 chunk 数据 —— 实测 7 ms，
    与 ``sf.info`` 同量级，所以 9 万行逐行量预算仍然便宜。
    """
    archive_path, member_id = zarr_path.split("::", 1)
    import zarr

    store = zarr.storage.ZipStore(archive_path, mode="r")
    root = zarr.open(store=store, mode="r")
    return int(root[f"{member_id}.wav"]["audio"].shape[-1])


class Qwen36WhisperThinkerRLHFDataset(_MiniCPMOThinkerRLHFDataset):
    """``RLHFDataset`` that measures prompt length with the tokenizer, always.

    直接继承 MiniCPM-o 5.0 的实现，因为：
      - processor 类名相同（``MiniCPMOProcessor``）
      - chat_template 与 tokenizer 的分工相同
      - 数据集过滤到 0 行的检测逻辑相同
      - 多模态编码（PIL RGB + float32 numpy + video frames）相同
    """

    pass


class Qwen36WhisperOmniRLHFDataset(_MiniCPMOOmniRLHFDataset):
    """Omni (image + audio + video) RL dataset for Qwen3.6-whisper thinker.

    直接继承 MiniCPM-o 5.0 的 OmniMix dataset 实现。新模型的 video 模态由
    ``model.visual`` 直接支持，但 MiniCPM-o 5.0 的 frames-as-images 路径与
    vLLM-Omni 侧的 ``process_videos`` 行为一致（均把 video 拆成 N images），
    所以无需改写 ``_process_multi_modal_info``。

    预计算 cache key 与 MiniCPM-o 5.0 实现相同：image/video 走 ``vision``
    subdirectory，audio 走 ``audio`` subdirectory，key 为文件路径 SHA-256。

    额外一步：**媒体感知的长度过滤**（2026-10-13），见
    :meth:`maybe_filter_out_long_prompts` 的说明。
    """

    def maybe_filter_out_long_prompts(self, dataframe=None):
        """上游的文本过滤 + 本类新增的**媒体预算**过滤。

        2026-10-13 真机事故：rollout 侧报
        ``Multimodal prompt produced 8303 tokens, exceeding rollout.prompt_length=3104``
        （上游 fail-loud，拒绝截断多模态序列）。原因是**上游过滤只量文本**：
        ``filter_overlong_prompts`` 走 tokenizer 路径（MiniCPM 的 processor
        不能渲染 chat template，见基类文档），量到的是 53 个文本 token，
        而这一行的图片在 rollout 侧会展开成 8080 个 ``<|image_pad|>``
        （2544x3231 的原图）。文本短、媒体大 ⇒ 过滤放行 ⇒ rollout 才炸。
        基类的 ``_warn_if_multimodal`` 早就把「媒体 token 不计入」写在告警里，
        这里把它从「告警」升级成「按预算剔除」。

        预算取 ``MINICPMO_MM_PROMPT_BUDGET``（run 脚本导出为
        ``ROLLOUT_PROMPT_LENGTH``），缺省 ``max_prompt_length + 32``。
        """
        dataframe = super().maybe_filter_out_long_prompts(dataframe)
        return self._filter_out_over_budget_media(dataframe)

    def _filter_out_over_budget_media(self, dataframe):
        """丢掉「文本 token + 媒体展开 token > 预算」的行，且**报数**。"""
        if dataframe is None or not getattr(self, "filter_overlong_prompts", False):
            return dataframe

        budget = int(os.environ.get(_MM_BUDGET_ENV, "0") or 0)
        if budget <= 0:
            budget = int(self.max_prompt_length) + 32

        total = len(dataframe)
        if not total:
            return dataframe

        kept_idx: list[int] = []
        dropped: list[tuple[int, int, int, int, str]] = []  # (idx, text, img, aud, why)
        with ThreadPoolExecutor(max_workers=_MM_FILTER_THREADS) as pool:
            costs = list(pool.map(lambda i: self._media_cost(dataframe[i]), range(total)))

        for i, (text_tokens, media_tokens, why) in enumerate(costs):
            if text_tokens + media_tokens <= budget:
                kept_idx.append(i)
            else:
                dropped.append((i, text_tokens, media_tokens, text_tokens + media_tokens, why))

        if not dropped:
            logger.info(
                "%s: 媒体预算过滤：%d 行全部 ≤ %d tokens（文本 + 媒体展开）。",
                type(self).__name__, total, budget,
            )
            return dataframe

        ratio = len(dropped) / total
        head = "; ".join(
            f"#{i} 文本{t}+媒体{m}={s}（{why}）" for i, t, m, s, why in dropped[:5]
        )
        logger.warning(
            "%s: 媒体预算过滤：按 %d tokens 丢掉 %d/%d 行（%.1f%%）。样例：%s",
            type(self).__name__, budget, len(dropped), total, ratio * 100.0, head,
        )
        if ratio > _max_drop_ratio():
            raise RuntimeError(
                f"{type(self).__name__}: 媒体预算过滤要丢掉 {ratio*100:.1f}% 的行（上限 "
                f"{_max_drop_ratio()*100:.1f}%）。这多半是配置问题而不是数据问题："
                f"预算 {budget}（{_MM_BUDGET_ENV}）相对媒体规模太小。两条正路："
                f"(1) 调大 rollout.prompt_length（脚本里 MAX_PROMPT_LENGTH / "
                f"ROLLOUT_PROMPT_LENGTH，注意训练侧 L=prompt+response 的显存代价）；"
                f"(2) 压低图片像素预算（Q36_IMAGE_MAX_PIXELS）。"
            )
        return dataframe.select(kept_idx)

    def _media_cost(self, row) -> tuple[int, int, str]:
        """一行 -> (文本 token 数, 媒体展开 token 数, 说明)。**只读文件头，不解码像素。**"""
        text_tokens = 0
        try:
            apply_kwargs = dict(**self.apply_chat_template_kwargs)
            apply_kwargs.pop("tokenize", None)
            apply_kwargs.pop("return_dict", None)
            apply_kwargs.pop("return_tensors", None)
            # 必须过 normalize_token_ids：transformers 5.x 下
            # ``apply_chat_template(tokenize=True)`` 返回的是 **BatchEncoding**
            # （``{'input_ids': [...], 'attention_mask': [...]}``），直接 ``len()``
            # 数出来是**字典键数 = 2**，不是 token 数。实测同一条 prompt：
            # ``len(out)=2``，真实 48 token。上游早就踩过这个坑并在
            # ``verl/utils/tokenizer/tokenizer.py:28`` 提供了这个 helper
            # （``rl_dataset.py:262`` 用的就是它），这里原先漏了。
            #
            # 后果不是「少算一点」：文本项恒等于 2，等于**整个文本长度项失效**。
            # 文本 3072 + 图 100 这种行本该丢，实测 102 放行 → rollout 侧再报
            # ``Multimodal prompt produced N tokens``，正是本过滤器要防的那件事。
            text_tokens = len(
                normalize_token_ids(
                    self.tokenizer.apply_chat_template(
                        row[self.prompt_key], add_generation_prompt=True, tokenize=True, **apply_kwargs
                    )
                )
            )
        except Exception as e:  # noqa: BLE001 - 量不出来就按 0 算，交给上游的老路径去管
            logger.debug("%s: 文本长度量不出（%r），按 0 计", type(self).__name__, e)

        media_tokens = 0
        why: list[str] = []
        try:
            messages = self._build_messages(row, key=self.prompt_key)
        except Exception as e:  # noqa: BLE001
            return text_tokens, 0, f"媒体解析失败({type(e).__name__})"

        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                kind = item.get("type")
                if kind == "image":
                    n = _image_pads_from_header(item)
                    if n is None:
                        why.append("图片尺寸读不到⇒按大图计")
                        n = _UNKNOWN_IMAGE_PADS
                    media_tokens += n
                    why.append(f"图{_short(item.get('image'))}={n}")
                elif kind == "audio":
                    n = self._audio_pads(item)
                    media_tokens += n
                    why.append(f"音频={n}")
                elif kind == "video":
                    # 视频在 rollout 侧被拆成 frames-as-images，帧数取决于解码器，
                    # 这里没有便宜且可靠的口径 —— 一律按超预算处理（本数据集只有
                    # 90 行视频，占 0.08%），并把原因写在日志里。
                    media_tokens += _UNKNOWN_VIDEO_PADS
                    why.append("视频⇒按超预算计")
        return text_tokens, media_tokens, ",".join(why)

    def _audio_pads(self, item) -> int:
        """音频展开出的 pad 数：问 checkpoint 处理器自己的公式（只读采样数）。

        2026-10-14：原来直接 ``getter(int(n_samples))`` 一定抛
        ``AttributeError: Qwen2Tokenizer has no attribute audio_start`` —— 本 ckpt 的
        tokenizer 是 Qwen 的，没有 MiniCPM-o tokenizer 的那套自定义属性，于是每次都
        静默回退到下面那段**手抄**的公式（hop=160/pool_step=5 硬编码）。实测两条路
        在本 ckpt 上给出的数相同（引擎侧 30/73/754 对训练侧 30/73/754），但手抄一份
        公式迟早和上游分叉 —— 所以这里把**引擎 ``get_hf_processor()`` 里那段属性补齐**
        照搬过来（vllm-omni ``minicpmo_5_0_omni_llm.py:3303-3316``），让训练侧用的就是
        引擎用的那一份实现；补齐失败/公式不存在时才回退。手抄公式留着当最后一道保险。
        """
        n_samples = _audio_samples_from_header(item)
        if n_samples is None:
            return _UNKNOWN_AUDIO_PADS
        proc = getattr(self, "processor", None)
        getter = getattr(proc, "get_audio_placeholder", None)
        if callable(getter):
            try:
                _ensure_minicpm_tokenizer_attrs(proc)
                # chunk_input=False 是**引擎的口径**（vllm-omni :3841
                # `get_audio_prompt_texts` 的默认值，注释写明 "it should be False to
                # avoid different process"）。True 会把同样的 unk 切成多个
                # `<|audio_start|>…<|audio_end|>` 段，`<unk>` 总数相同、哨兵数不同 ——
                # 这里数的是 pad，但口径保持一致省得下次有人按哨兵数去比。
                ph = getter(int(n_samples), chunk_input=False)
                n = str(ph).count("<unk>") or str(ph).count(UNK_STR)
                if n > 0:
                    return n
            except Exception as e:  # noqa: BLE001
                logger.debug("%s: get_audio_placeholder 失败（%r），回退到公式", type(self).__name__, e)
        # 回退：processing_minicpmo.MiniCPMOProcessor.get_audio_placeholder 的公式
        import math

        hop, pool_step = 160, 5
        feature_lens = math.ceil(int(n_samples) / hop)
        feature_lens = (feature_lens - 1) // 2 + 1
        return max(1, (feature_lens - pool_step) // pool_step + 1)
