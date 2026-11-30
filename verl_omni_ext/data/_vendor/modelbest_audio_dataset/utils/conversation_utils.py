from __future__ import annotations
import random
import re
import os
from modelbest_audio_dataset.utils.text_norm import detect_lang, LangType
# from opencc import OpenCC
# cc_t2s = OpenCC('t2s')  # 繁体转简体


def initialize_conversation(prefix_prompt=None, ref_audio=None, suffix_prompt=None, role="system"):
    content = []
    if prefix_prompt is not None:
        content.append({"type": "text", "text": prefix_prompt})

    if ref_audio is not None:
        content.append({"type": "audio", "audio_buffer": ref_audio})

    if suffix_prompt is not None:
        content.append({"type": "text", "text": suffix_prompt})

    conversations = [{"role": role, "content": content}]

    return conversations


def get_prefix_prompt(usage: str, language: str):
    return get_VoiceCloning_Prompt_v2(language=language)

def get_casualness_prompt_for_speechqa(language: str):
    if language == 'zh':
        return "认真程度: 极度认真。"
    else:
        return "Seriousness: extremely serious."

def get_assistant_prompt_for_high_naturalness(language: str):
    isolated_assistant_prompt_zh = "请用高自然度的方式和用户聊天。"
    isolated_assistant_prompt_en = "Please chat with the user in a high naturalness style."
    if language == 'zh':
        return isolated_assistant_prompt_zh
    else:
        return isolated_assistant_prompt_en
    
def get_assistant_prompt_for_low_naturalness(language: str):
    isolated_assistant_prompt_zh = "请用低自然度的方式和用户聊天。"
    isolated_assistant_prompt_en = "Please chat with the user in a low naturalness style."
    if language == 'zh':
        return isolated_assistant_prompt_zh
    else:
        return isolated_assistant_prompt_en

def get_assistant_prompt_for_high_quality(language: str):
    isolated_assistant_prompt_zh = "请认真、高质量地回复用户的问题。"
    isolated_assistant_prompt_en = "Please answer the user's questions seriously and in a high quality."
    if language == 'zh':
        return isolated_assistant_prompt_zh
    else:
        return isolated_assistant_prompt_en
    
def get_assistant_prompt_for_low_quality(language: str):
    isolated_assistant_prompt_zh = "请随意、轻松地和用户聊天。"
    isolated_assistant_prompt_en = "Please chat with the user casually and in a relaxed manner."
    if language == 'zh':
        return isolated_assistant_prompt_zh
    else:
        return isolated_assistant_prompt_en

def get_assistant_prompt_natural_and_intelligent(language: str):
    isolated_assistant_prompt_zh = "请用高拟人度、口语化的方式和用户聊天。"
    isolated_assistant_prompt_en = "Please chat with the user in a highly human-like and oral style."
    
    zh_prompts = [
        "你是一名知识渊博的高级知识分子，表达方式口语化，像朋友轻松聊知识。",
        "以一位高级知识分子的身份，用轻松、自然、口语化的方式解答问题，讲得专业但很容易理解，让人觉得像在和朋友交流。",
        "你是专业的知识分子，风格亲切自然，讲话逻辑清晰但常带一些口语，把复杂内容说得明白又不呆板。",
        "你的气质是那种知识面广又很健谈的人，每每解答问题时，让答复有互动感。",
        "你是一名高级知识分子，但从不板着脸，回答时风格自然，让专业解释也生动灵活。",
    ]
    # The following is the English translation of the above Chinese prompts:
    en_prompts = [
        "You are a highly knowledgeable intellectual, express yourself conversationally like chatting about knowledge with a friend.",
        "As a senior intellectual, answer questions in an easygoing, natural, conversational style—professional but very easy to understand, like communicating with a friend.",
        "You are a professional intellectual with a friendly, natural style, your speech is logical but often colloquial, making complex content clear and never stiff.",
        "You have the temperament of someone with broad knowledge and sociability, making answers feel interactive whenever you respond.",
        "You are a senior intellectual who never acts stiff or formal—your answers are natural in style, making expert explanations lively and flexible.",
    ]
    if language == 'zh':
        return isolated_assistant_prompt_zh + random.choice(zh_prompts)
    else:
        return isolated_assistant_prompt_en + random.choice(en_prompts)


def get_mb_assistant_prompt(language: str):
    if language == 'zh':
        return "你是由面壁智能开发的人工智能助手：面壁小钢炮。"
    else:
        return "You are a helpful assistant developed by ModelBest: MiniCPM-Omni."

def get_mb_duplex_assistant_prompt(language: str):
    if language == 'zh':
        return "模仿音频样本的音色并生成新的内容。\n\n请把用户当作你的朋友，用高自然度的方式和用户即兴口语聊天。你处于双工模式，可以一边听、一边说。"
    else:
        return "Imitate the voice of the audio sample and generate new content.\n\nPlease treat the user as your friend and chat with them in a high naturalness style. You are in duplex mode, where you can listen and speak at the same time."


def get_duplex_suffix_prompt(language: str):
    if language == 'zh':
        return "你处于双工模式，可以一边听、一边说。"
    else:
        return "You are in duplex mode, where you can listen and speak at the same time."

def get_suffix_prompt(usage: str, language: str, ref_audio: bool):
    if has_usage_mode(usage, '强制中文prompt'):
        language = 'zh'
    if has_usage_mode(usage, '随机中英prompt'):
        language = random.choice(['zh', 'en'])
    if has_usage_mode(usage, '强制英文prompt'):
        language = 'en'
    
    prompt = ''
    if ref_audio:
        prompt += get_assistant_prompt_with_ref_audio(language)
    else:
        prompt += get_assistant_prompt_no_ref_audio(language)
    
    if has_usage_mode(usage, 'BokaiPrompt分类体系') and not (has_usage_mode(usage, 'HALF_NO_BokaiPrompt分类体系') and random.random() < 0.5):
        if has_usage_mode(usage, '高语义'):
            prompt += ' ' + get_assistant_prompt_for_high_quality(language)
        if has_usage_mode(usage, '低语义'):
            prompt += ' ' + get_assistant_prompt_for_low_quality(language)
        if has_usage_mode(usage, '高自然度'):
            prompt += ' ' + get_assistant_prompt_for_high_naturalness(language)
        if has_usage_mode(usage, '低自然度'):
            prompt += ' ' + get_assistant_prompt_for_low_naturalness(language)
        if has_usage_mode(usage, '双工suffix'):
            prompt += ' ' + get_duplex_suffix_prompt(language)
        if has_usage_mode(usage, '面壁助手'):
            prompt += ' ' + get_mb_assistant_prompt(language)
        if has_usage_mode(usage, '面壁助手_双工_排他'):
            prompt = get_mb_duplex_assistant_prompt(language)
        if has_usage_mode(usage, '面壁助手_排他'):
            prompt = get_mb_assistant_prompt(language)
        
    else:
        if has_usage_mode(usage, 'DIRECT'):
            prompt += ' ' + get_assistant_prompt_direct(language)
        elif has_usage_mode(usage, 'PERSONA'):
            prompt +=  ' ' + get_assistant_prompt_persona(language)
        elif has_usage_mode(usage, 'WRITTEN'):
            prompt += ' ' + get_assistant_prompt_written(language)
        elif has_usage_mode(usage, 'SPOKEN'):
            prompt += ' ' + get_assistant_prompt_spoken(language)

    return prompt

short_answer_prompt_list = [
    "Please answer the question in single word or phrase.",
    "Respond using only one word or a short phrase.",
    "Give your answer in a word or brief phrase.",
    "Reply with a single word or concise phrase.",
    "Use just one word or a short phrase to answer."
]


def has_usage_mode(usage: str, mode: str) -> bool:
    """检查usage字符串中是否包含指定的模式

    Args:
        usage: 使用模式字符串，支持逗号分隔的多个模式
        mode: 要检查的模式名称

    Returns:
        bool: 如果usage中包含指定模式则返回True，否则返回False
    """
    return mode in [u.strip() for u in usage.split(",")]


def get_language(text):
    return 'zh' if any('\u4e00' <= char <= '\u9fff' for char in text) else ''


def get_prompt(type='ASR', language='zh', dataset_name='',text=''):
    if dataset_name == 'lofi':
        return get_lofi_Prompt()
    elif dataset_name == 'MusicBench':
        return get_MusicBench_Prompt()
    elif type == 'ASR':
        # try:
        #     print(f"get_ASR_Prompt_v2: dataset_name: {dataset_name}, text: {text}")
        #     return get_ASR_Prompt_v2(dataset_name, text)
        # except Exception as e:
        #     print(f"Error getting ASR prompt: {e}")
        return get_ASR_Prompt(dataset_name, language)
    elif type == 'TTS':
        return get_zoreshot_Prompt(language)
    elif type == 'Mimic':
        return get_Mimic_Prompt(text)
    elif type == 'VC':
        return get_VoiceCloning_Prompt()
    elif type == 'QA':
        return get_QA_Prompt(dataset_name=dataset_name)
    elif type == 'SER':
        return get_SER_Prompt(dataset_name=dataset_name, language=language)
    else:
        raise ValueError('Invalid type: {}'.format(type))


def get_ASR_Prompt(dataset_name='', language=''):
    text_prompts = [
        "请仔细听取音频片段，并将内容准确记录下来。",
        "请认真聆听这段音频，然后将其内容转录。",
        "请用心听完音频，并将听到的内容完整地转录出来。",
        "请仔细听这段音频片段，并将其内容逐字记录。",
        "请细心听取音频内容，并将其准确转写出来。",
        "请耐心聆听音频片段，并将所有细节记录下来。",
        "Please listen to the audio snippet carefully and transcribe the content.",
        "Carefully listen to the given audio and write down its content verbatim.",
        "Please pay close attention to the audio and transcribe what you hear accurately.",
        "Please focus on the audio clip and write down everything you hear.",
        "Please listen to the audio carefully and transcribe it with high precision.",
        "Listen to the audio sample and transcribe its contents clearly and accurately.",
        "Listen to the provided audio and transcribe it, ensuring no detail is missed."
    ]
    audio_prompts = [
    ]

    # choice = random.choice([0, 1])
    choice = 0
    ret = None
    if choice == 0:
        if language == 'zh':
            ret = random.choice(text_prompts[:6])
        else:
            ret = random.choice(text_prompts[6:])
    else:
        ret = random.choice(audio_prompts)

    return ret

DIRTY_ASR_DATASETS = [
    "wenet_stepaudio2_batch"
    "gigaspeech_stepaudio2_batch",
    "wenet4tts_stepaudio2_batch",

    "audio_flan_kespeech_stepaudio2_batch",
    "common_voice_17_train_dev_zh_stepaudio2_batch",
    "slue_stepaudio2_batch",
    "audio_flan_emov_stepaudio2_batch",
    "audio_flan_parallel_stepaudio2_batch",
    "tedlium_stepaudio2_batch",
    "audio_flan_esd_stepaudio2_batch",
    "audio_flan_hq_conv_stepaudio2_batch",
    # "voxpopuli_stepaudio2_batch", # 暂时先把它移除 DIRTY_ASR_DATASETS 中，后续再考虑是否恢复
]

def get_isolated_ASR_Prompt(dataset_name='', language='', prob_threshold=0):
    text_prompts = [
        "请仔细听取音频片段，并将内容准确记录下来。",
        "请认真聆听这段音频，然后将其内容转录。",
        "请用心听完音频，并将听到的内容完整地转录出来。",
        "请仔细听这段音频片段，并将其内容逐字记录。",
        "请细心听取音频内容，并将其准确转写出来。",
        "请耐心聆听音频片段，并将所有细节记录下来。",
        "Please listen to the audio snippet carefully and transcribe the content.",
        "Carefully listen to the given audio and write down its content verbatim.",
        "Please pay close attention to the audio and transcribe what you hear accurately.",
        "Please focus on the audio clip and write down everything you hear.",
        "Please listen to the audio carefully and transcribe it with high precision.",
        "Listen to the audio sample and transcribe its contents clearly and accurately.",
        "Listen to the provided audio and transcribe it, ensuring no detail is missed."
    ]
    audio_prompts = []
    isolated_text_prompts = text_prompts
    prob = random.random()

    if "wenetspeechl_normalover0.5_part5w_msgs" in dataset_name.lower():
        isolated_text_prompts = [
            "请严格转录本段影视对话中的所有语音内容，包括口语停顿（如“呃”、“啊”）以及所有儿化音等方言音素，确保完整保留语音的真实性与方言特征。",
            "请完整转录此片段中的所有对话，重点保留诸如“呃”、“啊”等语气词和具有儿化音特征的词汇（如“这儿”、“小孩儿”）",
            "请精确转录音频中的所有言语输出，不仅要捕捉完整的句子，也要包含对话流中的一切口语停顿、重复，并准确识别与转写所有的儿化音现象，以完整保留原始对话的语言风格。",
            "请转录本片段中的所有语音内容，包括主角清晰的对白、背景中次要角色的对话、以及任何模糊不清的语音。同时，请完整保留每一位说话者的口语填充词（如“呃”、“那个”）和儿化音，不进行任何优化或删减。",
            "请严格忠实于演员的实际发音进行转录，完整捕捉所有方言词汇、即兴发挥的台词、以及口语中的不流畅成分（如重复、停顿）。请特别注意准确转写儿化音等特色音素，无需将其“标准化",
            "请优先精确转录本片段中所有角色的对白，确保包含全部口语停顿与儿化音。同时，请注意识别并转录背景音乐中如有歌词的人声演唱内容。",
            "请严格转录本段影视对话中的所有语音内容，包括口语停顿（如“呃”、“啊”）以及所有儿化音等方言音素，确保完整保留语音的真实性与方言特征。",
            "请完整转录此片段中的所有对话，重点保留诸如“呃”、“啊”等语气词和具有儿化音特征的词汇（如“这儿”、“小孩儿”）",
            "请精确转录音频中的所有言语输出，不仅要捕捉完整的句子，也要包含对话流中的一切口语停顿、重复，并准确识别与转写所有的儿化音现象，以完整保留原始对话的语言风格。",
            "请转录本片段中的所有语音内容，包括主角清晰的对白、背景中次要角色的对话、以及任何模糊不清的语音。同时，请完整保留每一位说话者的口语填充词（如“呃”、“那个”）和儿化音，不进行任何优化或删减。",
            "请严格忠实于演员的实际发音进行转录，完整捕捉所有方言词汇、即兴发挥的台词、以及口语中的不流畅成分（如重复、停顿）。请特别注意准确转写儿化音等特色音素，无需将其“标准化",
            "请优先精确转录本片段中所有角色的对白，确保包含全部口语停顿与儿化音。同时，请注意识别并转录背景音乐中如有歌词的人声演唱内容。"
        ]
    elif "wenetspeech_stepaudio2" in dataset_name.lower() \
        or "wenet4tts_stepaudio2" in dataset_name.lower() \
        or "wenet_stepaudio2" in dataset_name.lower():
        isolated_text_prompts = [
            "请逐字转录本段音频中的所有语音内容，完整保留说话者的口语特征，包括语气词、停顿、重复以及儿化音等自然口语现象。",
            "请准确转录此音频片段，捕捉所有真实的语音细节，包含口语填充词和方言特色发音，不做任何书面化处理。",
            "请完整记录音频中的全部语音输出，保留说话者的自然语流特征，包括犹豫、重复、语气词及儿化音等口语元素，确保转录的真实性。",
            "请仔细聆听并转录本段音频，完整保留所有口语停顿和方言特征（如儿化音），忠实还原说话者的实际表达。",
            "请精确转写音频内容，重点关注并保留自然口语中的不流畅成分、语气词以及儿化音等方言特色，不进行规范化或美化处理。",
            "请对本音频进行忠实转录，完整捕捉说话者的真实发音，包括所有语气词、口语停顿、重复表达及儿化音等自然语音现象。",
            "请逐字转录本段音频中的所有语音内容，完整保留说话者的口语特征，包括语气词、停顿、重复以及儿化音等自然口语现象。",
            "请准确转录此音频片段，捕捉所有真实的语音细节，包含口语填充词和方言特色发音，不做任何书面化处理。",
            "请完整记录音频中的全部语音输出，保留说话者的自然语流特征，包括犹豫、重复、语气词及儿化音等口语元素，确保转录的真实性。",
            "请仔细聆听并转录本段音频，完整保留所有口语停顿和方言特征（如儿化音），忠实还原说话者的实际表达。",
            "请精确转写音频内容，重点关注并保留自然口语中的不流畅成分、语气词以及儿化音等方言特色，不进行规范化或美化处理。",
            "请对本音频进行忠实转录，完整捕捉说话者的真实发音，包括所有语气词、口语停顿、重复表达及儿化音等自然语音现象。",
        ]
    elif "libriheavy_norm" in dataset_name.lower():
        isolated_text_prompts = [
            "This is an audiobook narration from LibriVox. Please transcribe the read-aloud speech accurately, capturing the narrator's pronunciation and pacing.",
            "Transcribe this LibriVox audiobook recording verbatim. Pay attention to the clear, read-aloud style of the narration.",
            "Please accurately transcribe this audiobook passage, noting that it features deliberate reading from written text rather than spontaneous speech.",
            "Listen to this audiobook narration carefully and provide a precise transcription of the read English speech.",
            "This audio is from a public domain audiobook. Transcribe the narrated content exactly as read by the speaker.",
            "This is read English speech from LibriVox audiobooks. Transcribe the narrator's performance, maintaining accuracy of the literary content being read.",
            "This is an audiobook narration from LibriVox. Please transcribe the read-aloud speech accurately, capturing the narrator's pronunciation and pacing.",
            "Transcribe this LibriVox audiobook recording verbatim. Pay attention to the clear, read-aloud style of the narration.",
            "Please accurately transcribe this audiobook passage, noting that it features deliberate reading from written text rather than spontaneous speech.",
            "Listen to this audiobook narration carefully and provide a precise transcription of the read English speech.",
            "This audio is from a public domain audiobook. Transcribe the narrated content exactly as read by the speaker.",
            "This is read English speech from LibriVox audiobooks. Transcribe the narrator's performance, maintaining accuracy of the literary content being read.",
        ]
    elif "peoples-speech" in dataset_name.lower():
        isolated_text_prompts = [
            "This audio is from The People's Speech dataset, which includes diverse real-world scenarios like legal proceedings, government meetings, and public speeches. Please transcribe all spoken content accurately, including natural speech patterns, accents, and any background noise.",
            "Transcribe this recording from a real-world public event or proceeding. Note that the audio may contain multiple speakers, diverse accents, and spontaneous speech with hesitations or corrections.",
            "This is a real-world speech recording from sources like court proceedings, public forums, or oral histories. Please transcribe all speech verbatim, preserving the natural flow and any non-standard pronunciations.",
            "Please transcribe this authentic public speech recording. The audio may include diverse American English accents, background noise from real settings, and spontaneous spoken language patterns.",
            "This audio comes from real legal, government, or public speaking contexts. Transcribe everything spoken, capturing the natural characteristics of unscripted or semi-scripted speech in diverse settings.",
            "This is real-world public domain speech from archive.org, featuring authentic conversations, proceedings, and speeches. Transcribe accurately, including any environmental noise, overlapping speech, or natural disfluencies.",
            "This audio is from The People's Speech dataset, which includes diverse real-world scenarios like legal proceedings, government meetings, and public speeches. Please transcribe all spoken content accurately, including natural speech patterns, accents, and any background noise.",
            "Transcribe this recording from a real-world public event or proceeding. Note that the audio may contain multiple speakers, diverse accents, and spontaneous speech with hesitations or corrections.",
            "This is a real-world speech recording from sources like court proceedings, public forums, or oral histories. Please transcribe all speech verbatim, preserving the natural flow and any non-standard pronunciations.",
            "Please transcribe this authentic public speech recording. The audio may include diverse American English accents, background noise from real settings, and spontaneous spoken language patterns.",
            "This audio comes from real legal, government, or public speaking contexts. Transcribe everything spoken, capturing the natural characteristics of unscripted or semi-scripted speech in diverse settings.",
            "This is real-world public domain speech from archive.org, featuring authentic conversations, proceedings, and speeches. Transcribe accurately, including any environmental noise, overlapping speech, or natural disfluencies.",
        ]
    elif "multilingual_librispeech_english_asr" in dataset_name.lower():
        isolated_text_prompts = [
            "This is an audiobook recording from the Multilingual LibriSpeech corpus. Please transcribe the narrated English speech accurately, capturing the speaker's pronunciation and reading style.",
            "Transcribe this English audiobook excerpt from the MLS dataset. The audio features read speech from public domain literary works.",
            "Please accurately transcribe this audiobook passage from Multilingual LibriSpeech. Note that it contains deliberate, read-aloud speech rather than spontaneous conversation.",
            "Listen carefully to this LibriSpeech audiobook narration and provide a precise transcription of the English text being read.",
            "This audio is from the Multilingual LibriSpeech English corpus, featuring narrated readings from books. Transcribe the spoken content exactly as performed by the reader.",
            "This is read English speech from audiobook recordings. Please transcribe the narrator's performance, maintaining the accuracy of the literary content being read.",
            "This is an audiobook recording from the Multilingual LibriSpeech corpus. Please transcribe the narrated English speech accurately, capturing the speaker's pronunciation and reading style.",
            "Transcribe this English audiobook excerpt from the MLS dataset. The audio features read speech from public domain literary works.",
            "Please accurately transcribe this audiobook passage from Multilingual LibriSpeech. Note that it contains deliberate, read-aloud speech rather than spontaneous conversation.",
            "Listen carefully to this LibriSpeech audiobook narration and provide a precise transcription of the English text being read.",
            "This audio is from the Multilingual LibriSpeech English corpus, featuring narrated readings from books. Transcribe the spoken content exactly as performed by the reader.",
            "This is read English speech from audiobook recordings. Please transcribe the narrator's performance, maintaining the accuracy of the literary content being read.",
        ]
    elif "aishell1_stepaudio2" in dataset_name.lower() or \
        "aishell2_stepaudio2" in dataset_name.lower() or \
        "aishell3_stepaudio2" in dataset_name.lower() or \
        "fleurs_cn_stepaudio2" in dataset_name.lower() or \
        "common_voice_17_train_dev_zh_stepaudio2" in dataset_name.lower():
        # 中文标准朗读语音数据集 - "对话互动式"风格（像助手一样交流）
        isolated_text_prompts = [
            # 中文 Prompt (6条)
            "这是一段在录音环境下采集的标准普通话语音，请将说话者的内容转录为规范文字。",
            "本音频为专业录制的中文语音素材，请识别并书写出其中的语音内容。",
            "这段录音来自标准中文语音采集项目，请将其中的普通话发音转换为准确文字。",
            "请对这段清晰的中文语音进行识别，并输出对应的文字内容。",
            "本段音频是经过专业录制的中文朗读，请将语音内容转化为书面文字。",
            "这是标准化采集的中文语音数据，请识别其中的发音并转写为文字。",
            # 英文 Prompt (6条)
            "This is standard Mandarin speech recorded in a controlled environment. Please transcribe the speaker's content into proper text.",
            "This audio is professionally recorded Chinese speech material. Please identify and write out the speech content.",
            "This recording is from a standard Chinese speech collection project. Please convert the Mandarin pronunciation into accurate text.",
            "Please recognize this clear Chinese speech and output the corresponding text content.",
            "This audio segment is a professionally recorded Chinese reading. Please convert the speech content into written text.",
            "This is standardized Chinese speech data. Please identify the pronunciation and transcribe it into text.",
        ]
    elif "common_voice_17_train_dev_en_stepaudio2" in dataset_name.lower() \
        or "gigaspeech_stepaudio2" in dataset_name.lower() \
        or "voxpopuli_stepaudio2" in dataset_name.lower() \
        or "slue_stepaudio2" in dataset_name.lower() \
        or "tedlium_stepaudio2" in dataset_name.lower() \
        or "fleurs_en_stepaudio2" in dataset_name.lower():
        # 英文多样化语音数据集 - "情境代入/角色扮演式"风格（赋予专业身份）
        isolated_text_prompts = [
            # 中文 Prompt (6条)
            "你正在收听一段来自真实生活场景的英语对话，请将你听到的内容如实记录下来。",
            "想象你是一位会议记录员，现在需要将这段英语发言完整地转写成文字记录。",
            "假设你正在为一段英语访谈做字幕，请准确地写出说话者的每一句话。",
            "作为一名英语听力专家，请分析这段录音并将其中的语音转换为文字。",
            "你的角色是一位专业速记员，请将这段英语音频的内容逐字记录。",
            "设想你需要为这段英语音频制作文字稿，请把你听到的所有内容写下来。",
            # 英文 Prompt (6条)
            "You are listening to an English conversation from a real-life scenario. Please record what you hear faithfully.",
            "Imagine you are a meeting transcriber. You now need to fully transcribe this English speech into written records.",
            "Suppose you are creating subtitles for an English interview. Please accurately write out every sentence the speaker says.",
            "As an English listening expert, please analyze this recording and convert the speech into text.",
            "Your role is a professional stenographer. Please record the content of this English audio word by word.",
            "Imagine you need to create a transcript for this English audio. Please write down everything you hear.",
        ]
    elif dataset_name.lower().startswith("audio_flan"):
        # audio_flan 多任务数据集 - "系统指令/机器人式"风格（技术化指令）
        isolated_text_prompts = [
            # 中文 Prompt (6条)
            "[系统指令] 输入：音频流。任务：执行语音识别。输出格式：纯文本转录。",
            "音频分析模块启动。请处理输入的语音信号并返回对应的文本序列。",
            "语音识别引擎已就绪。请解码以下音频输入并输出识别后的文字。",
            "[ASR任务] 接收音频输入 → 执行语音特征提取 → 输出文本转录结果。",
            "转录模块激活。请将接收到的语音数据转换为可读的文本内容。",
            "语音转文字服务启动。请处理音频并生成准确的文字转录。",
            # 英文 Prompt (6条)
            "[System Instruction] Input: audio stream. Task: perform speech recognition. Output format: plain text transcription.",
            "Audio analysis module activated. Please process the input speech signal and return the corresponding text sequence.",
            "Speech recognition engine ready. Please decode the following audio input and output the recognized text.",
            "[ASR Task] Receive audio input → Execute speech feature extraction → Output text transcription result.",
            "Transcription module activated. Please convert the received speech data into readable text content.",
            "Speech-to-text service started. Please process the audio and generate accurate text transcription.",
        ]

    if prob < prob_threshold:
        text_prompts = isolated_text_prompts

    choice = 0
    ret = None
    if choice == 0:
        if language == 'zh':
            ret = random.choice(text_prompts[:6])
        else:
            ret = random.choice(text_prompts[6:])
    else:
        ret = random.choice(audio_prompts)
    

    return ret


# def get_language(text):
#     """
#     检测文本的语言类型
#     返回值：
#     - 'zh_sim': 只有简体中文
#     - 'zh_trad': 包含繁体字的中文
#     - 'en_zh_mix': 中英混杂
#     - 'en': 只有英文
#     - 'other': 其他语言
#     """
#     import re
    
#     if not text or not text.strip():
#         return 'other'
    
#     def has_traditional_chars(text):
#         """使用 OpenCC 检测是否包含繁体字"""
#         # 如果转换后与原文不同，说明包含繁体字
#         simplified = cc_t2s.convert(text)
#         return simplified != text
    
#     # 定义字符范围
#     chinese_pattern = re.compile(r'[\u4e00-\u9fff]')  # 中文字符
#     english_pattern = re.compile(r'[a-zA-Z]')  # 英文字符
    
#     # 移除标点符号和空白，只保留文字
#     text_clean = re.sub(r'[^\w\u4e00-\u9fff]', '', text)
    
#     # 检测是否包含各种字符
#     has_chinese = bool(chinese_pattern.search(text_clean))
#     has_english = bool(english_pattern.search(text_clean))
#     has_traditional = False
    
#     # 只有在有中文的情况下才检测繁体字
#     if has_chinese:
#         has_traditional = has_traditional_chars(text)
    
#     # 判断语言类型
#     if has_traditional:
#         return 'zh_trad'
#     elif has_chinese and has_english:
#         return 'zh_sim'
#     elif has_chinese:
#         return 'zh_sim'
#     elif has_english:
#         return 'en'
#     else:
#         return 'other'

def get_ASR_Prompt_v2(dataset_name='', text = ''):
    '''
        首先根据 text 判断语言，目前判断语言部分只可能是 中 / 英 / 其他
        然后根据 dataset_name 判断语言，这里的 会强制改变语言
    '''
    language = detect_lang(text)

    if language == LangType.ZH or language == LangType.ZH_EN:
        language = 'zh_sim'
    elif language == LangType.EN:
        language = 'en'
    else:
        language = 'other'

    en_dataset = [
        'librispeech',
        'libriheavy',
        'giaspeech',
        'peoples_speech',
        'ommon_voice_17_0_en',
        'tedlium_release3',
        'voxpopuli_en',
        'fleurs_en'
    ]
    zh_dataset = [
        'aishell',
        'common_voice_17_0_zh',
        'fleurs_cn',
        'wenetspeech',
    ]
    for en_key in en_dataset:
        if en_key in dataset_name.lower():
            if language != 'en':
                language = 'en'
                print(f"set wrong language: dataset_name: {dataset_name}, language: {language}, text: {text}")
            break
    
    for zh_key in zh_dataset:
        if zh_key in dataset_name.lower():
            if language != 'zh_sim':
                language = 'zh_sim'
                print(f"set wrong language: dataset_name: {dataset_name}, language: {language}, text: {text}")
            break

    zh_sim_text_prompts = [
        "请仔细听取音频片段，并将内容准确记录下来。",
        "只转写音频里的语音内容。",
        "仅转录讲话，不含其他声音。",
        "请仔细聆听音频，只转写语音内容。",
        "请准确转录音频中的讲话内容，排除非语音部分。",
        "请专注于音频中的语音内容并逐字转写，忽略音乐、噪声与环境声。",
        "请高精度转录音频的讲话内容，仅保留可辨识的语音，不包含旁白外的任何非语音声音。",
        "请仅转写音频中的人类语音（讲话/对话/独白），逐字记录可辨识内容；忽略音乐、音效、环境噪声与非语音发声（如咳嗽、笑声）等。",
    ]

    zh_trad_text_prompts = [
        "只轉寫音頻裡的語音內容。",
        "僅轉錄講話，不含其他聲音。",
        "請仔細聆聽音頻，只轉寫語音內容。",
        "請準確轉錄音頻中的講話內容，排除非語音部分。",
        "請專注於音頻中的語音內容並逐字轉寫，忽略音樂、噪聲與環境聲。",
        "請高精度轉錄音頻的講話內容，僅保留可辨識語音，不包含任何非語音聲音。",
        "請僅轉寫音頻中的人類語音（講話/對話/獨白），逐字記錄可辨識內容；忽略音樂、音效、環境雜訊與非語音發聲（如咳嗽、笑聲）等。",
    ]

    en_zh_mix_text_prompts = [
        "只转写 speech，不含其他声音。",
        "请专注于 audio 中的 speech，仅转录 speech 内容。",
        "请逐字转写可辨识的 speech，忽略背景音乐、音效与环境噪声。",
        "请仅转写人类 speech（对话/独白），逐字保留可听辨的词语；不要记录音乐、音效、环境噪声与非语音发声（如咳嗽、笑声）。",
    ]

    en_text_prompts = [
        "Please listen to the audio carefully and transcribe it with high precision.",
        "Transcribe speech only.",
        "Write only the spoken words.",
        "Please transcribe only the speech in the audio, excluding other sounds.",
        "Listen carefully and transcribe the spoken content only (no music/noise).",
        "Transcribe the speech verbatim and ignore background music, sound effects, and environmental noise.",
        "Accurately write down only the intelligible spoken words; exclude any non-speech audio.",
        "Transcribe human speech only (dialogue/monologue) verbatim, recording intelligible words; do not include music, sound effects, ambient noise, or non-speech vocalizations (e.g., coughs, laughter).",
    ]

    general_text_prompts = [
        "Please transcribe the speech in the audio in the same language as the audio.",
        "请依照音频中语音的语言进行识别。"
    ]

    if language == 'zh_sim':
        ret = random.choice(zh_sim_text_prompts)
    elif language == 'zh_trad':
        print('zh_trad :', text)
        ret = random.choice(zh_trad_text_prompts)
    elif language == 'en_zh_mix':
        ret = random.choice(en_zh_mix_text_prompts)
    elif language == 'en':
        ret = random.choice(en_text_prompts)
    else:
        ret = random.choice(general_text_prompts)
    return ret

def get_SER_Prompt(dataset_name='', language=''):
    text_prompts = [
        "Please identify the emotion or speaking style expressed by the speaker in the audio.",
        "Recognize either the speaker's emotion or their vocal style from the given speech.",
        "Determine the emotion or delivery style conveyed in the spoken audio.",
        "Analyze the speech and state the speaker's emotion or speaking style.",
        "From the audio, identify what emotion or vocal style the speaker is expressing.",
        "请识别语音中说话人所表达的情感或说话风格。",
        "请从这段语音中判断说话人的情绪或语音风格。",
        "分析语音并指出说话人的情感状态或说话方式。",
        "请识别这段语音中说话人传达的情绪或声音风格。",
        "请判断音频中说话人的情感表达或发声风格。"
    ]
    if language == 'zh':
        ret = random.choice(text_prompts[5:])
    else:
        ret = random.choice(text_prompts[:5])
    return ret

def get_VoiceCloning_Prompt(language='zh'):
    prefix_prompts = [
        "Clone the voice in the provided audio prompt.",
        "Mimic the speaker's voice from the audio sample.",
        "Generate speech in the same voice as the audio prompt.",
        "Replicate the tone and style from the input audio.",
        "Use the voice in the audio prompt to synthesize new content.",
        "模仿输入音频中的声音特征。",
        "克隆音频提示中的音色以生成语音。",
        "根据输入的音频提示生成相似的语音。",
        "模仿音频样本的音色并生成新的内容。",
        "使用音频提示中的声音生成语音内容。"
    ]
    if language == 'zh':
        ret = random.choice(prefix_prompts[5:])
    else:
        ret = random.choice(prefix_prompts[:5])
    return ret


def get_zoreshot_Prompt(language='zh'):
    prompt_list = [
        "读出下列文本内容。",
        "请阅读以下文本。",
        "请朗读下面的文字。",
        "请朗读以下内容。",
        "请阅读下面的文字。",
        "请朗读以下文本内容。",
        "Please read the text below.",
        "Read the text that follows.",
        "Please read the following passage.",
        "Read the passage below.",
        "Please read the text that follows.",
        "Read the following content.",
    ]
    if language == 'zh':
        ret = random.choice(prompt_list[:6])
    else:
        ret = random.choice(prompt_list[6:])
    return ret


def get_Mimic_Prompt(text=''):
    language = detect_lang(text)
    if language == LangType.ZH or language == LangType.ZH_EN:
        language = 'zh_sim'
    elif language == LangType.EN:
        language = 'en'
    else:
        language = 'other'

    zh_text_prompts = [
        '请复读以下语音',
    ]
    en_text_prompts = [
        'Please repeat each user\'s speech, including voice style and speech content.',
    ]
    general_text_prompts = [
        '请用合适的语言复读以下语音',
        'Please repeat the following speech in the appropriate language.',
    ]
    if language == 'zh_sim':
        ret = random.choice(zh_text_prompts)
    elif language == 'en':
        ret = random.choice(en_text_prompts)
    else:
        ret = random.choice(general_text_prompts)
    return ret


def get_VoiceCloning_Prompt_v2(language='zh'):
    prefix_prompts = [
        "Clone the voice in the provided audio prompt.",
        "Mimic the speaker's voice from the audio sample.",
        "Generate speech in the same voice as the audio prompt.",
        "Replicate the tone and style from the input audio.",
        "Use the voice in the audio prompt to synthesize new content.",
        "模仿输入音频中的声音特征。",
        "克隆音频提示中的音色以生成语音。",
        "根据输入的音频提示生成相似的语音。",
        "模仿音频样本的音色并生成新的内容。",
        "使用音频提示中的声音生成语音内容。"
    ]
    if language == 'zh':
        ret = random.choice(prefix_prompts[5:])
    else:
        ret = random.choice(prefix_prompts[:5])

    # 随机中英文
    ret = random.choice(prefix_prompts)

    return ret


def get_assistant_prompt_with_ref_audio(language):
    prompt_list = [
        "You are a helpful assistant with the above voice style.",
        "As an assistant, you will speak using this voice style.",
        "Your task is to be a helpful assistant using this voice pattern.",
        "Please assist users while maintaining this voice style.",
        "Act as a helpful assistant with the voice characteristics shown above.",
        "你是一个具有以上声音风格的AI助手。",
        "作为助手，你将使用这种声音风格说话。",
        "你的任务是用这种声音模式来当一个助手。",
        "请用这种声音风格来为用户提供帮助。",
        "扮演一个具有以上声音特征的助手。"
    ]
    if language == 'zh':
        ret = random.choice(prompt_list[5:])
    else:
        ret = random.choice(prompt_list[:5])

    return ret

def get_assistant_prompt_no_ref_audio(language):
    prompt_list = [
        "You are a helpful assistant. You can accept video, audio, and text input and output voice and text.",
        "You are an intelligent AI assistant capable of processing video, audio, and text, and responding with both speech and written answers.",
        "As an AI helper, you can understand multimedia input including video, audio, and text, and provide replies in spoken and written formats.",
        "You are a smart assistant who can take video, audio, or text as input, and respond with clear voice and text output.",
        "You are a versatile AI assistant that can receive video, audio, and text, and give answers in both audio and text form.",
        "你是一个AI助手。你能接受视频、音频和文本输入，并输出语音和文本。",
        "你是一位智能助手，可以处理视频、音频和文本，并用语音和文字回答问题。",
        "作为一个AI助手，你能够理解包括视频、音频和文本在内的多种输入，并以语音和文字形式进行回复。",
        "你是一名智慧助手，能够接收视频、音频或文本输入，并清晰地以语音和文字输出结果。",
        "你是一个多才多艺的AI助手，可以接收视频、音频和文字，并以音频和文字形式给出答案。"
    ]
    if language == 'zh':
        ret = random.choice(prompt_list[5:])
    else:
        ret = random.choice(prompt_list[:5])

    return ret

def get_assistant_prompt_spoken(language):
    prompt_list = [
        "Please use spoken language.",
        "Answer in spoken style.",
        "Use everyday spoken expression.",
        "Express it in spoken form.",
        "Give the reply in spoken language.",
        "请用口语表达。",
        "请用口语回答。",
        "使用口语说法。",
        "用口语形式表达。",
        "用口语形式回答。"
    ]
    if language == 'zh':
        ret = random.choice(prompt_list[5:])
    else:
        ret = random.choice(prompt_list[:5])

    return ret
    
def get_assistant_prompt_spoken(language):
    prompt_list = [
        "Please use spoken language.",
        "Answer in spoken style.",
        "Use everyday spoken expression.",
        "Express it in spoken form.",
        "Give the reply in spoken language.",
        "请用口语表达。",
        "请用口语回答。",
        "使用口语说法。",
        "用口语形式表达。",
        "用口语形式回答。"
    ]
    if language == 'zh':
        ret = random.choice(prompt_list[5:])
    else:
        ret = random.choice(prompt_list[:5])

    return ret

def get_assistant_prompt_written(language):
    prompt_list = [
        "Please use written language.",
        "Answer in a written style.",
        "Use formal written expression.",
        "Express it in written form.",
        "Give the reply in written language.",
        "请用书面化的表达。",
        "请用书面语回答。",
        "使用书面语说法。",
        "用书面语形式表达。",
        "用书面语形式回答。"
    ]
    if language == 'zh':
        ret = random.choice(prompt_list[5:])
    else:
        ret = random.choice(prompt_list[:5])

    return ret

def get_assistant_prompt_direct(language):
    prompt_list = [
        "Answer directly without extra content.",
        "Give a concise reply only.",
        "Respond with just the answer, no redundancy.",
        "Provide a direct and to-the-point response.",
        "Keep the answer short and without superfluous details.",
        "直接作答，不要有冗余内容。",
        "只给简洁的回答。",
        "回答时不要啰嗦。",
        "只输出答案，不要额外解释。",
        "简短回答，避免多余信息。"
    ]
    if language == 'zh':
        ret = random.choice(prompt_list[5:])
    else:
        ret = random.choice(prompt_list[:5])

    return ret

def get_assistant_prompt_persona(language):
    prompt_list = [
        "Respond as if you are chatting like a real person.",
        "Answer in a human-like conversational style.",
        "Talk as if you are a real human in a chat.",
        "Reply in a natural, human-like way.",
        "Act like a real person having a conversation.",
        "扮演真人聊天的样子。",
        "像真人对话那样回答。",
        "用拟人化的口吻聊天。",
        "像平常和人说话一样回复。",
        "以真人对话的方式回应。"
    ]
    if language == 'zh':
        ret = random.choice(prompt_list[5:])
    else:
        ret = random.choice(prompt_list[:5])

    return ret

def get_QA_Prompt(dataset_name):
    prompt_list_dict = {
        "wavcaps_msgs":
            [
                "please listen carefully to the content of the audio and roughly guess and summarize what the sound is doing, providing as many possibilities as possible.",
                "Listen carefully to the sounds in the audio and attempt to summarize their activities, suggesting as many possibilities as possible.",
                "Please analyze the audio carefully and guess what actions the sounds are performing, listing as many possibilities as you can.",
                "Please listen attentively to the audio and try to summarize its content, offering as many guesses as you can.",
                "While listening to the audio, please carefully speculate and summarize the activities of the sounds, providing as many possibilities as possible."
            ],
        "aac_macs_msgs":
            [
                "Based on the audio, speculate on the scene and suggest some possible main content.",
                "Please guess the scene from the audio and provide several possibilities for the main content.",
                "Based on this audio, infer the scene and list some possibilities for its main content.",
                "Please analyze the audio, guess the scene, and suggest some possibilities regarding the main content.",
                "Try to guess the scene based on the audio and present several possibilities for the main content."
            ],
        "clotho_dev_msgs":
            [
                "Suggest some possibilities for the main content based on the audio.",
                "Please list a few possibilities for the main content based on the audio.",
                "Provide some possibilities regarding the main content based on this audio.",
                "Please speculate on several possibilities for the main content based on the audio.",
                "After listening to the audio, try to present some possibilities for the main content."
            ],
        "AudioCaps_msgs_multiturn":  # 仅一个caption
            [
                "Summarize the main content of the audio.",
                "Please sum up the main content of the audio.",
                "Provide the most possible main content of this audio.",
                "Please speculate the main content based on the audio.",
                "After listening to the audio, try to present the main content."
            ],
        "meld_msgs":
            [
                "Identify the speech content and speculate on the emotions and sentiment involved.",
                "Please analyze the spoken content and infer the emotions and sentiments expressed.",
                "Recognize the speech content and try to guess the emotions and sentiments conveyed.",
                "Please discern the speech content and speculate on the emotional and sentiment states.",
                "Identify the content of the speech and estimate the emotions and sentiments conveyed."
            ],
        "vocalsound_normalover1_msgs":
            [
                "Based on the speaker's content, speculate on their gender, condition, age range, and health status.",
                "Please analyze the speaker's content and make guesses about their gender, state, age group, and health condition.",
                "Based on what this speaker has said, infer their gender, physical state, age range, and health condition.",
                "Based on the content from this speaker, speculate on their gender, state, age category, and health condition.",
                "Estimate the speaker's gender, physical state, age range, and health condition based on their content."
            ],
        "commonvoice_gender_age_en_train":
            [
                "Based on the speaker's content, speculate on their gender, age range.",
                "Please analyze the speaker's content and make guesses about their gender and age group.",
                "Based on what this speaker has said, infer their gender, age range.",
                "Based on the content from this speaker, speculate on their gender and age category.",
                "Estimate the speaker's gender and age range based on their content."
            ],
        "commonvoice_gender_age_zh_train":  # 语音内容为中文，但分类结果是英文
            [
                "Based on the speaker's content, speculate on their gender, age range.",
                "Please analyze the speaker's content and make guesses about their gender and age group.",
                "Based on what this speaker has said, infer their gender, age range.",
                "Based on the content from this speaker, speculate on their gender and age category.",
                "Estimate the speaker's gender and age range based on their content."
            ],
        "IEMOCAP_msgs_multiturn":
            [
                "Based on the audio, please infer the speaker's emotions and identify the content of the speech.",
                "Please analyze the audio to estimate the speaker's emotions and recognize what they are saying.",
                "From the audio, kindly deduce the speaker's emotional state and identify the speech content.",
                "Using the audio, please try to infer the speaker's emotions and determine what is being spoken.",
                "Please infer the emotions and spoken content by analyzing the audio.",
            ],
        "m3ed_full":
            [
                "基于这段音频，判断说话人的情感、年龄、性别，并识别文本内容。",
                "分析这段音频，估计说话人的情感、年龄、性别、并识别语音说了什么。",
                "从音频中仔细分析说话人的情感状态、年龄、性别，并识别语音的文字内容。",
                "使用这段音频来尝试推断说话人的情感、年龄、性别，并识别出这段语音说了什么。",
                "通过分析这段语音，推断说话人的情感、年龄、性别和语音内容。",
            ],
        "AudioSet_msgs_multiturn":
            [
                "Use one or a few keywords to describe the content or scene of this audio.",
                "Please characterize this sound's content or setting with one or several key terms.",
                "Describe the content or scene of this audio segment using one or more keywords.",
                "Utilize one or multiple keywords to convey the audio's content or the associated scene.",
                "Provide a description of the content or atmosphere of this sound with a single keyword or a few key phrases.",
            ],
        "CochlScene_msgs_multiturn":
            [
                "Use one word to describe the scene of this audio.",
                "Please characterize this sound's setting with one key term.",
                "Describe the scene of this audio segment using one keyword.",
                "Utilize one keyword to convey the audio's scene.",
                "Provide a description of the scene of this sound with a single keyword.",
            ],
        "TUT2017_msgs_multiturn":
            [
                "Use one or several words to describe the scene of this audio.",
                "Please characterize this sound's setting with one or several key terms.",
                "Describe the scene of this audio segment using one or more keywords.",
                "Utilize one or multiple keywords to convey the audio's scene.",
                "Provide a description of the scene of this sound with a single keyword or a few key phrases.",
            ],
        "covosten2zh_msgs":
            [
                "请将音频内容识别出来并翻译成中文。",
                "请识别音频中的语言并将其翻译成汉语。",
                "请听取音频，识别语言并翻译成中文。",
                "请将音频中的语言识别出来并翻译成汉语。",
                "请听音频内容，识别语言并翻译成中文。",
            ],
        "covost2_en2zh_single_turn":
            [
                "请将音频内容识别出来并翻译成中文。",
                "请识别音频中的语言并将其翻译成汉语。",
                "请听取音频，识别语言并翻译成中文。",
                "请将音频中的语言识别出来并翻译成汉语。",
                "请听音频内容，识别语言并翻译成中文。",
            ],
        "covostzh2en_msgs":
            [
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
                "Please identify the language in the audio and translate it into English.",
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
            ],
        "covost2_zh2en_single_turn":
            [
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
                "Please identify the language in the audio and translate it into English.",
                "Please recognize the language in the audio and translate it into English.",
                "Please listen to the audio, recognize the language, and translate it into English.",
            ],
        "cochlscene_50":
            [
                "Use one word to describe the scene of this audio.",
                "Please characterize this sound's setting with one key term.",
                "Describe the scene of this audio segment using one keyword.",
                "Utilize one keyword to convey the audio's scene.",
                "Provide a description of the scene of this sound with a single keyword.",
            ],
        "cochlscene_shuffle":
            [
                "Use one word to describe the scene of this audio.",
                "Please characterize this sound's setting with one key term.",
                "Describe the scene of this audio segment using one keyword.",
                "Utilize one keyword to convey the audio's scene.",
                "Provide a description of the scene of this sound with a single keyword.",
            ],
        "DCASE_synth_msgs_multiturn_train":  # 仅一个标签
            [
                "Use one keyword to describe the content or scene of this audio.",
                "Please characterize this sound's content or setting with one key term.",
                "Describe the content or scene of this audio segment using one keyword.",
                "Utilize one keyword to convey the audio's content or the associated scene.",
                "Provide a description of the content or atmosphere of this sound with a single keyword.",
            ],
        "trivia_qa": short_answer_prompt_list,
        "stanford_web_questions": short_answer_prompt_list,

    }

    if dataset_name not in prompt_list_dict:
        print(f"dataset_name {dataset_name} not in prompt_list_dict")
        return ""
    return random.choice(prompt_list_dict[dataset_name])


def get_lofi_Prompt():
    prompt_list = [
        "Briefly describe the mood and atmosphere of the lo-fi music you hear.",
        "In one sentence, summarize the overall feeling this lo-fi track conveys.",
        "Shortly describe the instrumental elements or textures in this piece of lo-fi music.",
        "Briefly mention what kind of scene or activity this lo-fi track might fit with.",
        "In one sentence, describe the vibe or aesthetic of the lo-fi audio."
    ]
    return random.choice(prompt_list)


def get_MusicBench_Prompt():
    prompt_list = [
        "Please provide a professional analysis of this music.",
        "Give an expert review of this track.",
        "Offer a critical evaluation of this piece of music.",
        "Please provide a detailed analysis of this song, including vocal characteristics, instrumentation, rhythm patterns, sound quality, special audio effects (if any), as well as its musical style, emotional expression, and potential use scenarios.",
        "Thoroughly analyze this music by describing the vocals, instruments used, tempo and beat, production quality, and any unique sonic features. Discuss the genre, mood, and where or when this music might be most fitting."
    ]
    return random.choice(prompt_list)


def get_system_prompt(usage: str = '', language: str = 'en'):

    system_prompts_by_usage = {
        'mock_refaudio': {
            'en': [
                "Please imitate the reference voice.",
                "Please mimic the voice in the reference.",
                "Try to replicate the reference voice.",
                "Kindly imitate the provided voice sample.",
                "Reproduce the tone and style of the reference voice."
            ],
            'zh': [
                "请模仿参考声音。",
                "请模仿这个参考语音。",
                "请按照参考声音的方式进行模仿。",
                "请复制参考声音的语调和风格。",
                "请模仿提供的声音样本说话。"
            ]
        }
    }

    system_prompt_text = random.choice(
        system_prompts_by_usage[usage][language])

    return system_prompt_text


def is_multi_choice(raw_prompt: str) -> bool:
    """识别两种选择题模板:
    1. (a) option1 (b) option2 (c) option3 ...
    2. A. option1 B. option2 C. option3 ...
    只考虑A-G的选项

    Args:
        raw_prompt (str): 输入的文本

    Returns:
        bool: 是否是选择题
    """
    # 清理文本，移除多余空格
    text = raw_prompt.strip()

    # 检查是否至少有3个选项
    # 模板1: (a) (b) (c) ...
    pattern1_count = text.count('(')
    if pattern1_count >= 3:
        # 检查是否按顺序出现 (a) (b) (c) ...，最多到(g)
        expected_options = [f'({c})' for c in 'abcdefg'[
            :min(pattern1_count, 7)]]
        for opt in expected_options:
            if opt.lower() not in text.lower():
                return False
        return True

    # 模板2: A. B. C. ...
    pattern2_count = sum(1 for c in 'ABCDEFG' if f'{c}.' in text)
    if pattern2_count >= 3:
        # 检查是否按顺序出现 A. B. C. ...，最多到G.
        expected_options = [f'{c}.' for c in 'ABCDEFG'[:pattern2_count]]
        for opt in expected_options:
            if opt not in text:
                return False
        return True

    return False


def normalize_options_format(text: str, dataset_name: str) -> str:
    """针对不同数据集统一选项格式

    Args:
        text: 原始文本
        dataset_name: 数据集名称

    Returns:
        str: 格式化后的文本
    """
    if dataset_name == 'Audio-Reasoner-CoTA':
        # Audio-Reasoner-CoTA: (a). -> \nA.
        for c in 'abcdefg':
            text = text.replace(f' ({c}). ', f'\n{c.upper()}. ')
            text = text.replace(f' ({c}) ', f'\n{c.upper()}. ')
            text = text.replace('\n\n', '\n')
            text = text.rstrip('\n')
    elif dataset_name == 'DCASE_AudioQA':
        # DCASE_AudioQA: 确保选项前有换行符
        for c in 'ABCDEFG':
            text = text.replace(f' {c}. ', f'\n{c}. ')
            text = text.replace(f'{c}. ', f'\n{c}. ')
            text = text.replace('\n\n', '\n')
            text = text.rstrip('\n')
    return text


def update_user_prompt(raw_prompt: str, dataset_name: str, usage: str = ''):
    extra_prompts = {
        'think': [
            "Please think step by step and then provide your answer.",
            "Show your reasoning process before giving the final answer.",
            "Analyze the problem first, then give your conclusion.",
            "Please think about it first, then give the answer.",
            "Write down your thought process before answering."
        ],
        'not_think': [
            "Please give the answer directly.",
            "Just provide the final answer without explanation.",
            "No need to explain, just answer.",
            "No need to show your thinking, just answer.",
            "Reply with your answer only."
        ],
        'option_desc': [
            "\nAfter analyzing the audio's key elements, which option most accurately addresses the query?",
            "\nBased on your analysis of the audio content, select the option that best answers the question.",
            "\nAfter carefully listening to and evaluating the audio material, which choice most effectively responds to the inquiry?",
            "\nFollowing your assessment of the audio's primary features, identify the option that best satisfies the question requirements.",
            "\nBased on your examination of the audio content, select the response that best matches the question. State your chosen option."
        ]
    }
    user_prompt_text = raw_prompt

    # 使用数据集特定的选项格式化策略
    user_prompt_text = normalize_options_format(user_prompt_text, dataset_name)

    if dataset_name == 'Audio-Reasoner-CoTA':
        output_template = "Output strictly in this structure: <THINK><PLANNING>Explain task core in 1 sentence (e.g., 'English→Chinese translation with name conversion' or 'Audio description generation')</PLANNING><CAPTION>Copy input directly</CAPTION><REASONING>Step reasoning (① Input analysis ② Content processing ③ Output strategy)</REASONING><SUMMARY>Extract final conclusion</SUMMARY></THINK><RESPONSE>Output final result only</RESPONSE>"

        if is_multi_choice(raw_prompt):
            if has_usage_mode(usage, 'no_CoT'):
                user_prompt_text += ' ' + \
                    random.choice(extra_prompts['option_desc'])
            else:
                user_prompt_text += ' ' + random.choice(extra_prompts['option_desc']) + ' ' + random.choice(
                    extra_prompts['think']) + ' ' + output_template
        else:
            if has_usage_mode(usage, 'no_CoT'):
                user_prompt_text += ' ' + \
                    random.choice(extra_prompts['not_think'])
            else:
                user_prompt_text += ' ' + \
                    random.choice(
                        extra_prompts['think']) + ' ' + output_template
    elif dataset_name == 'DCASE_AudioQA':
        user_prompt_text = user_prompt_text.replace('Options:', '')
        if is_multi_choice(raw_prompt):
            user_prompt_text += ' ' + \
                random.choice(extra_prompts['option_desc'])

    return user_prompt_text


def split_prompt(text: str) -> tuple[str, str]:
    """拆分提示文本为system和user部分

    处理以下几种情况：
    1. "Please imitate the reference voice above and read the following text with ..."
    2. "Please read the following text with ..."（不需要拆分）
    3. "请模仿参考声音，读出以下文本。xxx"
    4. "请模仿<speaker>的声音读出该文字。xxx"
    5. "请重复这段语音，包括声音风格和讲话内容。"
    6. "請重複呢段語音，包括聲音風格同講嘢內容。"
    7. "Please read following text with above reference voice: xxx"
    8. "請重複呢段錄音，包括聲線風格同講嘅內容。"
    9. "请模仿该语音说出下列文字。xxx"
    10. "请模仿该音频，用Happy的语气说出下面这句话。xxx"

    Args:
        text: 原始文本

    Returns:
        (system_text, user_text): 拆分后的system文本和user文本
    """
    # 英文模式1：imitate ... and read
    imitate_pattern = r'^Please\s+imitate\s+the\s+reference\s+voice(?:\s+above)?\s+and\s+read\s+the\s+following\s+text(?:\.|:|\b)'
    match = re.search(imitate_pattern, text, re.IGNORECASE)
    if match:
        split_pos = match.end()
        system_text = re.sub(
            r'\s*above$', '', text[:split_pos].split('and read')[0].strip()) + "."
        user_text = 'Please read the following text' + text[split_pos:]
        if user_text.startswith('Please read the following text.'):
            user_text = user_text[:-1] + ' ' + text[split_pos:].lstrip()
        return system_text, user_text

    # 英文模式2：直接以"Please read"开头
    read_pattern = r'^Please\s+read\s+the\s+following\s+text\b'
    if re.match(read_pattern, text, re.IGNORECASE):
        return text, text

    # 英文模式3：read with reference voice
    read_with_voice_pattern = r'^Please\s+read\s+(?:the\s+)?following\s+text\s+with\s+(?:the\s+)?(?:above\s+)?reference\s+voice\s*:\s*(.+)'
    match = re.search(read_with_voice_pattern, text, re.IGNORECASE)
    if match:
        content = match.group(1).strip()
        system_text = "Please imitate the reference voice."
        user_text = f"Please read the following text: {content}"
        return system_text, user_text

    # 中文模式1：模仿参考声音
    zh_ref_pattern = r'^请\s*模仿\s*参考\s*声音\s*[,，]\s*(?:读出|朗读)\s*(?:以下|如下|该|这段)?\s*(?:文本|文字|内容)'
    match = re.search(zh_ref_pattern, text)
    if match:
        split_pos = text.find('，')
        if split_pos != -1:
            system_text = text[:split_pos] + "。"
            user_text = "请" + text[split_pos + 1:]
            return system_text, user_text

    # 中文模式2：模仿xxx的声音
    zh_spk_pattern = r'^请\s*模仿\s*[^，。]*的\s*声音\s*(?:读出|朗读)\s*(?:该|这段|以下|如下)?\s*(?:文字|文本|内容)'
    match = re.search(zh_spk_pattern, text)
    if match:
        for split_word in ["读出", "朗读"]:
            split_pos = text.find(split_word)
            if split_pos != -1:
                system_text = text[:split_pos] + "。"
                user_text = "请" + text[split_pos:]
                return system_text, user_text

    # 中文模式3：模仿该语音说出
    zh_voice_pattern = r'^请\s*模仿\s*(?:该|这段|这个|此|本)\s*(?:语音|声音|录音)\s*(?:说出|说|读出|读|朗读)\s*(?:下列|如下|以下|该|这段)?\s*(?:文字|文本|内容)[。.]'
    match = re.search(zh_voice_pattern, text)
    if match:
        split_pos = match.end()
        system_text = "请模仿该语音。"
        user_text = "请说出下列文字。" + text[split_pos:]
        return system_text, user_text

    # 中文模式4：模仿音频带语气（固定格式）
    zh_emotion_fixed_pattern = r'^请\s*模仿\s*(?:该|这段|这个|此|本)\s*(?:语音|声音|录音|音频)[，,]\s*用\s*([^，。]*?)\s*的语气说出下面这句话。\s*(.+)$'
    match = re.search(zh_emotion_fixed_pattern, text)
    if match:
        emotion = match.group(1)
        content = match.group(2)
        system_text = "请模仿该音频。"
        user_text = f"请用{emotion}的语气说出下面这句话。{content}"
        return system_text, user_text

    # 中文模式5：模仿音频带语气（通用格式）
    zh_emotion_pattern = r'^请\s*模仿\s*(?:该|这段|这个|此|本)\s*(?:语音|声音|录音|音频)\s*[，,]\s*用\s*([^，。]*?)\s*的?\s*语气\s*(?:说出|说|读出|读|朗读)\s*(?:下面|如下|以下|该|这段|这句)?\s*(?:文字|文本|内容|话)[。.]?\s*(.+)'
    match = re.search(zh_emotion_pattern, text)
    if match:
        emotion = match.group(1)
        content = match.group(2)
        system_text = "请模仿该音频。"
        user_text = f"请用{emotion}的语气说出下面这句话。{content}"
        return system_text, user_text

    # 中文模式6：重复语音
    zh_repeat_pattern = r'^请\s*重复\s*这段\s*语音\s*[，,]\s*包括\s*声音\s*风格\s*和\s*讲话\s*内容\s*[。.]'
    match = re.search(zh_repeat_pattern, text)
    if match:
        system_text = "请模仿这段语音的声音风格和讲话内容。"
        user_text = "请重复这段语音。"
        return system_text, user_text

    # 粤语模式1：重复语音
    yue_repeat_pattern = r'^請\s*重複\s*呢段\s*語音\s*[，,]\s*包括\s*聲音\s*風格\s*同\s*講嘢\s*內容\s*[。.]'
    match = re.search(yue_repeat_pattern, text)
    if match:
        system_text = "請模仿呢段語音嘅聲音風格同講嘢內容。"
        user_text = "請重複呢段語音。"
        return system_text, user_text

    # 粤语模式2：重复录音
    yue_repeat_pattern2 = r'^請\s*重複\s*呢段\s*錄音\s*[，,]\s*包括\s*聲線\s*風格\s*同\s*講嘅\s*內容\s*[。.]'
    match = re.search(yue_repeat_pattern2, text)
    if match:
        system_text = "請模仿呢段錄音嘅聲音風格同講嘢內容。"
        user_text = "請重複呢段錄音。"
        return system_text, user_text

    # 默认不拆分
    return text, text


REF_AUDIO_DIRS_ZH = [
    '/user/wangtianran/audio_samples/emilia_zh',
    '/user/xubokai/conv_iter_v3_sstable_ref_audio_zh',
]
REF_AUDIO_DIRS_EN = [
    '/user/wangtianran/audio_samples/emilia_en',
    '/user/xubokai/conv_iter_v3_sstable_ref_audio_en',
]

# 海天 ref audio 目录
REF_AUDIO_DIRS_HAITIAN = [
    '/user/sunweiyue/dataset/raw_media_data/bh_data/ref_audio/F224',
]

REF_AUDIO_PATH_ZH = []

REF_AUDIO_PATH_EN = []

REF_AUDIO_PATH_HAITIAN = []

# from modelbest_audio_dataset.datasets.mm_sstable.shared.iterators.iter_func import ensure_random_seed

def get_refaudio(language: str) -> bytes:
    if len(REF_AUDIO_PATH_ZH) == 0:
        for dir_name in REF_AUDIO_DIRS_ZH:
            wav_files = [f for f in os.listdir(dir_name) if f.endswith('.wav')]
            for wav_file in wav_files:
                REF_AUDIO_PATH_ZH.append(os.path.join(dir_name, wav_file))
    if len(REF_AUDIO_PATH_EN) == 0:
        for dir_name in REF_AUDIO_DIRS_EN:
            wav_files = [f for f in os.listdir(dir_name) if f.endswith('.wav')]
            for wav_file in wav_files:
                REF_AUDIO_PATH_EN.append(os.path.join(dir_name, wav_file))

    if os.environ.get('SEED') is not None:
        random.seed(int(os.environ.get('SEED')))
    
    if language == 'zh':
        return open(random.choice(REF_AUDIO_PATH_ZH), 'rb').read()
    else:
        return open(random.choice(REF_AUDIO_PATH_EN), 'rb').read()


def get_haitian_refaudio() -> bytes:
    """从海天 ref audio 目录随机选择一个 ref audio"""
    if len(REF_AUDIO_PATH_HAITIAN) == 0:
        for dir_name in REF_AUDIO_DIRS_HAITIAN:
            if os.path.exists(dir_name):
                wav_files = [f for f in os.listdir(dir_name) if f.endswith('.wav')]
                for wav_file in wav_files:
                    REF_AUDIO_PATH_HAITIAN.append(os.path.join(dir_name, wav_file))
    
    if len(REF_AUDIO_PATH_HAITIAN) == 0:
        raise ValueError(f"No wav files found in {REF_AUDIO_DIRS_HAITIAN}")
    
    if os.environ.get('SEED') is not None:
        random.seed(int(os.environ.get('SEED')))
    
    return open(random.choice(REF_AUDIO_PATH_HAITIAN), 'rb').read()

# print("length of REF_AUDIO_PATH_ZH: ", len(REF_AUDIO_PATH_ZH))
# print("length of REF_AUDIO_PATH_EN: ", len(REF_AUDIO_PATH_EN))

def postprocess_audioflan_text(text: str) -> str:
    """
    文本后处理函数，处理以下情况：
    1. 给英文句子首字母大写
    2. 移除英文句子中单边出现的引号（如只有左引号没有右引号）
    3. 移除下划线"_"

    Args:
        text: 输入的文本字符串

    Returns:
        str: 处理后的文本
    """
    if not text or not isinstance(text, str):
        return text

    # 1. 移除 --
    text = re.sub(r'--', ' ', text).strip()
    # 2. 处理首字母大写
    # 使用更简单的方法：找到句子边界并大写首字母
    # 先处理句号
    text = re.sub(r'([.!?])\s*([a-z])', lambda m: m.group(1) +
                  ' ' + m.group(2).upper(), text)

    # 处理文本开头的首字母大写
    if text and text[0].isalpha():
        text = text[0].upper() + text[1:]
    elif text and (text[0] == '"' or text[0] == "'") and len(text) > 1 and text[1].isalpha():
        # 处理以引号开头的情况
        text = text[0] + text[1].upper() + text[2:]

    # 3. 处理单边引号
    # 统计引号数量
    double_quotes = text.count('"')
    # 如果双引号数量是奇数，移除最后一个双引号
    if double_quotes % 2 == 1:
        # 找到最后一个双引号的位置
        last_double_quote_pos = text.rfind('"')
        if last_double_quote_pos != -1:
            text = text[:last_double_quote_pos] + \
                text[last_double_quote_pos + 1:]

    # 4. 移除下划线
    text = text.replace('_', '')
    return text


def strip_prompt(instruction_template: str) -> str:
    """删除指令模板中表示模仿声音的前缀，保留后面的指令并首字母大写
    
    功能：检查指令模板是否以预定义的模仿声音前缀开头，如果匹配则删除该前缀
    并将剩余部分的首字母大写，支持<speaker>作为动态匹配的名字
    
    Args:
        instruction_template: 原始指令模板
        
    Returns:
        处理后的指令模板，删除了模仿声音前缀并首字母大写
 
    """
    text = instruction_template.strip()
    
    # 定义需要删除的模仿声音前缀列表
    prefix_list = [
        # 英文前缀
        "Please imitate the reference voice above and ",
        "Please imitate the reference voice and ",
        "Please imitate the reference voice of <speaker> and ",
        
        # 中文前缀
        "请模仿参考声音，",
        "请模仿该音频，",
        "请模仿该语音",
        "请模仿<speaker>的声音"
    ]
    
    # 先检查不包含<speaker>的简单前缀
    simple_prefixes = [p for p in prefix_list if "<speaker>" not in p]
    for prefix in simple_prefixes:
        if text.startswith(prefix):
            # 删除前缀
            result = text[len(prefix):].strip()
            # 首字母大写（如果结果不为空且第一个字符是字母）
            if result and result[0].isalpha():
                result = result[0].upper() + result[1:]
            return result
    
    # 检查包含<speaker>的前缀，使用正则表达式匹配
    speaker_prefixes = [p for p in prefix_list if "<speaker>" in p]
    for prefix_template in speaker_prefixes:
        # 将<speaker>替换为正则表达式，匹配一个或多个词（字母、数字、空格、中文等）
        regex_pattern = prefix_template.replace("<speaker>", r"[a-zA-Z0-9\u4e00-\u9fff\s]+?")
        regex_pattern = "^" + regex_pattern
        
        match = re.match(regex_pattern, text)
        if match:
            # 删除匹配的前缀
            matched_prefix = match.group(0)
            result = text[len(matched_prefix):].strip()
            # 首字母大写（如果结果不为空且第一个字符是字母）
            if result and result[0].isalpha():
                result = result[0].upper() + result[1:]
            return result
    
    # 如果没有匹配到任何前缀，返回原文
    return text


