from __future__ import annotations
# from modelbest_audio_dataset.cross_level.reader.dataloader.audio_segment import (
#     AUDIO_DATASET_SEGMENT_TYPE, DEFAULT_AUDIO_SEGMENT_CONFIG, DEFAULT_FILTER_CONFIG,
#     AudioSegmentConfig, AudioSegmentFilterConfig
# )
import json
import os
from pydantic import BaseModel
# Original audio_turn_based was in single_column_datasets which has been removed
# for distribution. Provide a stub config class so downstream typing still resolves.
from pydantic import BaseModel as _BaseModel


class AudioTurnBasedToMMConvConfig(_BaseModel):
    """stub: original `single_column_datasets.audio_turn_based.shared.iterator.AudioTurnBasedToMMConvConfig`
    was removed for distribution."""
    pass


from modelbest_audio_dataset.datasets.omni_duplex.shared.iterators.omni_duplex_streaming_conv_iterator import OmniDuplexStreamingConvConfig
from modelbest_audio_dataset.datasets.passage_level.shared.iterators.raw_conv_iterator import CTC_filter_config, SegmentedConv_filter_config
from typing import Optional
from pydantic import BaseModel, Field
from modelbest_audio_dataset.datasets.passage_level.shared.iterators.tts_iterator import TTSIterConfig
from modelbest_audio_dataset.datasets.passage_level.shared.iterators.asr_iterator import AudioSegmentConfig
from modelbest_audio_dataset.datasets.passage_level.shared.iterators.asr_filter import AudioSegmentFilterConfig, filter_asr_sentence_with_transcription, DEFAULT_FILTER_CONFIG
from modelbest_audio_dataset.datasets.dialect.shared.iterators.asr_iterator import DialectAudioSegmentConfig, DEFAULT_DIALECT_AUDIO_SEGMENT_CONFIG
from modelbest_audio_dataset.datasets.dialect.shared.iterators.asr_filter import DEFAULT_DIALECT_FILTER_CONFIG

de_filter_config = AudioSegmentFilterConfig()

ASR_PT_FILTER_CONFIG = AudioSegmentFilterConfig(
    audio_max_duration=30,
    audio_min_duration=0.5,
    max_segment_loss=0.1
)

ASR_SFT_FILTER_CONFIG = AudioSegmentFilterConfig(
    audio_max_duration=30,
    audio_min_duration=0.5,
    max_segment_loss=0.1
)

TTS_ITER_CONFIG = TTSIterConfig(
)

RAW_CONV_FILTER_CONFIG = CTC_filter_config(
)

class TrainUnitFilterConfig(BaseModel):
    """
    训练单元过滤配置，汇总各 iterator 的过滤参数
    
    参数名与对应 iterator 的参数名一致，方便查找和配置
    """

    # passage_level ASR 迭代器配置 (asr_iterator.py:172-173)
    asr_audio_segment_config: AudioSegmentConfig = Field(
        default_factory=AudioSegmentConfig,
        description="ASR音频分段配置：控制segment合并为group的时长范围和间隔")
    
    asr_audio_segment_filter_config: AudioSegmentFilterConfig = Field(
        default_factory=AudioSegmentFilterConfig,
        description="ASR音频过滤配置：控制时长、loss、语言、语速等过滤条件")

    # passage_level TTS 迭代器配置 (tts_iterator.py:380)
    tts_iter_config: TTSIterConfig = Field(
        default_factory=TTSIterConfig,
        description="TTS迭代器配置：控制segment时长、静音、语音占比、ASR质量等")

    # passage_level 分段对话迭代器配置 (raw_conv_iterator.py:1244-1245)
    segmented_conv_filter_config: SegmentedConv_filter_config = Field(
        default_factory=SegmentedConv_filter_config,
        description="分段对话过滤配置：控制segment时长、视频帧处理、speaker overlap等")
    
    segmented_conv_ctc_filter_config: CTC_filter_config = Field(
        default_factory=CTC_filter_config,
        description="CTC过滤配置：控制单字CTC概率、ASR loss阈值等")

    # dialect 方言迭代器配置 (dialect/asr_iterator.py:182-183)
    dialect_audio_segment_config: DialectAudioSegmentConfig = Field(
        default_factory=DialectAudioSegmentConfig,
        description="方言音频分段配置：比passage_level更宽松的时长和间隔设置")
    
    dialect_audio_segment_filter_config: AudioSegmentFilterConfig = Field(
        default_factory=lambda: DEFAULT_DIALECT_FILTER_CONFIG.model_copy(),
        description="方言音频过滤配置：比passage_level更宽松的过滤条件")

    # omni_duplex 全双工对话配置
    omni_duplex_streaming_conv_filter_config: OmniDuplexStreamingConvConfig = Field(
        default_factory=OmniDuplexStreamingConvConfig,
        description="全双工流式对话配置：控制ASR引擎、speaker ID、参考音频、对话时长等")

    # audio_turn_based 轮次对话配置
    audio_turn_based_to_mm_conv_config: AudioTurnBasedToMMConvConfig = Field(
        default_factory=AudioTurnBasedToMMConvConfig,
        description="音频轮次对话转换配置")


DEFAULT_TRAIN_UNIT_FILTER_CONFIG = TrainUnitFilterConfig()

OMNI_DUPLEX_STREAMING_CONV_FILTER_CONFIG = OmniDuplexStreamingConvConfig(
    asr_engine_priority='paraformer',
    ai_speaker_id='ai',
    user_speaker_id='user',
    raw_video_fps=10.0,
    ref_audio_min_duration=5,
    ref_audio_max_duration=7,
    ref_audio_group_max_silence=3,
    max_conv_total_duration_for_omni=40,
    max_conv_total_duration_for_audio=120
)


def save_filter_configs(output_dir="./filter_configs"):
    os.makedirs(output_dir, exist_ok=True)
    globals_dict = globals()
    for var_name, value in globals_dict.items():
        if var_name.endswith("_FILTER_CONFIG"):
            # mode='json' 自动处理 Enum key 和 set 等类型
            json_str = value.model_dump_json(indent=2)
            with open(os.path.join(output_dir, f"{var_name}.json"), "w", encoding="utf-8") as f:
                f.write(json_str)


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    output_dir = os.path.join(project_root, '..', '..', 'modelbest-audio-dataset',
                              'modelbest_audio_dataset', "datasets", "configs", "thunlp", "filter_configs")
    save_filter_configs(output_dir=output_dir)
    print(f"Filter configs saved to {output_dir}")
