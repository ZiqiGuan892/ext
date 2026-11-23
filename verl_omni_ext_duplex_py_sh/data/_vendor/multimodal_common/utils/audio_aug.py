from __future__ import annotations
import torch
# [data-audio migration - Plan C] torchaudio 顶层 import 在 msadapter 下会崩
# （加载 C++ 原生库 libtorchaudio）。改为惰性代理：import 期零副作用，
# 真正调用 torchaudio 功能时才导入并抛清晰错误。见
# docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md（方案 C）。
from minicpmo_lazy_torchaudio import torchaudio
import random
import os
import io
from glob import glob
import soundfile as sf
import numpy as np
import scipy.signal

import matplotlib.pyplot as plt


class AudioAugmentor:
    """
    音频数据增强器，支持混响、噪声叠加、变速等音频增强操作。
    
    主要功能：
    - 混响增强：使用真实/模拟RIR或Sox效果添加混响
    - 噪声增强：按指定SNR添加背景噪声
    - 变速扰动：随机改变音频速度（保持音高）
    - 静音填充：在音频开头或结尾添加静音段
    
    使用示例：
        augmentor = AudioAugmentor(
            snr_db_range=(5, 20),
            prob_reverb=0.8,
            prob_noise=0.9,
        )
        augmented_audio = augmentor(audio_bytes)
    """
    
    def __init__(
        self,
        snr_db_range=(-5, 20),
        snr_distribution=None,
        rir_dirs_real=None,
        rir_dirs_sim=None,
        noise_dirs=None,
        prob_reverb=1.0,
        prob_noise=1.0,
        prob_real_rir=0.3,
        prob_sim_rir=0.4,
        rir_energy_threshold=0.98,
        sample_rate=16000,
        device="cpu",
        visualize_rir=False,
        prob_padding=0.3,
        max_padding_ratio=0.2,
        silence_reference_rms=0.1,
        noise_weight_method="uniform",
    ):
        """
        初始化音频增强器。
        
        Args:
            snr_db_range: tuple, 信噪比范围(min_snr, max_snr)，单位dB。
                          例如(-5, 20)表示SNR在-5dB到20dB之间随机选择。
            snr_distribution: callable, 可选的SNR采样分布函数。
                              如果为None，使用均匀分布。
            rir_dirs_real: dict, 真实RIR目录及其权重，格式为{目录路径: 权重}。
                           例如{"/path/to/real_rirs": 1.0}
            rir_dirs_sim: dict, 模拟RIR目录及其权重，格式同上。
            noise_dirs: dict, 噪声目录及其权重，格式同上。
            prob_reverb: float, 应用混响的概率，范围[0, 1]。
            prob_noise: float, 应用噪声的概率，范围[0, 1]。
            prob_real_rir: float, 使用真实RIR的概率（相对于混响操作）。
            prob_sim_rir: float, 使用模拟RIR的概率（相对于混响操作）。
                          注意: prob_real_rir + prob_sim_rir <= 1，
                          剩余概率使用Sox混响效果。
            rir_energy_threshold: float, RIR能量截断阈值，范围(0, 1]。
                                  用于截断RIR尾部低能量部分。
            sample_rate: int, 目标采样率，所有音频会重采样到该采样率。
            device: str, 计算设备，"cpu" 或 "cuda"。
            visualize_rir: bool, 是否可视化RIR能量分布（用于调试）。
            prob_padding: float, 在音频开头或结尾添加静音的概率。
                          开头和结尾各有prob_padding的概率被选中。
            max_padding_ratio: float, 最大静音填充长度占音频长度的比例。
                               实际填充比例在[0.05, max_padding_ratio]之间随机。
            silence_reference_rms: float, 静音音频的参考RMS功率。
                                   当输入音频为全静音时，使用此值作为参考来计算噪声缩放。
                                   0.1 对应大约 -20dB 的信号强度。
            noise_weight_method: str, 噪声数据集采样权重计算方法，可选值：
                                 - "uniform": 均匀权重，每个数据集采样概率相同（默认）
                                 - "linear": 线性权重，按数据集文件数量设置权重
                                 - "sqrt": 平方根权重，按文件数量的平方根设置权重（推荐）
                                 注意：当不同噪声数据集大小差异很大时，建议使用 "sqrt"。
        """
        self.snr_db_range = snr_db_range
        self.snr_distribution = snr_distribution
        self.rir_energy_threshold = rir_energy_threshold
        self.sample_rate = sample_rate
        self.device = device
        self.visualize_rir = visualize_rir
        self.prob_padding = prob_padding
        self.max_padding_ratio = max_padding_ratio
        self.silence_reference_rms = silence_reference_rms
        self.noise_weight_method = noise_weight_method
        
        # 验证权重方法参数
        valid_weight_methods = ["uniform", "linear", "sqrt"]
        if noise_weight_method not in valid_weight_methods:
            raise ValueError(f"noise_weight_method 必须是 {valid_weight_methods} 之一，当前值: {noise_weight_method}")

        # 设置默认值
        if rir_dirs_real is None:
            rir_dirs_real = {
                "/user/guijiancheng/resources/RIRS_NOISES/real_rirs_isotropic_noises": 1.0
            }
        if rir_dirs_sim is None:
            rir_dirs_sim = {
                "/user/guijiancheng/resources/RIRS_NOISES/simulated_rirs/smallroom": 1.0,
                "/user/guijiancheng/resources/RIRS_NOISES/simulated_rirs/mediumroom": 1.0,
                "/user/guijiancheng/resources/RIRS_NOISES/simulated_rirs/largeroom": 1.0,
            }
        if noise_dirs is None:
            noise_dirs = {
                # "/user/guijiancheng/resources/RIRS_NOISES/pointsource_noises": 1.0,
                "/user/guijiancheng/resources/aug_audio/free-sound": 1.0,
                "/user/guijiancheng/resources/aug_audio/back_noise": 1.0,
                "/user/guijiancheng/raw_audio/WHAM!/WHAM!/wham_noise": 1.0,
                "/user/guijiancheng/raw_audio/TUT2017/audios": 1.0,
                "/user/guijiancheng/raw_audio/musan_audio/music": 1.0
            }

        # 概率设置
        self.prob_reverb = prob_reverb
        self.prob_noise = prob_noise
        self.prob_real_rir = prob_real_rir
        self.prob_sim_rir = prob_sim_rir
        self.prob_sox = 1 - prob_real_rir - prob_sim_rir
        assert self.prob_sox >= 0, "RIR 概率之和不能超过 1"

        # 扫描文件（按目录分组，每个目录有权重）
        # 对于 RIR 目录，排除文件名包含 'noise' 的文件（避免将噪声文件误当作 RIR）
        # RIR 目录使用均匀权重（通常各类型房间数量差异不大）
        self.rir_dirs_real, self.rir_files_real = self._scan_audio_dirs_weighted(
            rir_dirs_real, exclude_noise=True, weight_method="uniform"
        )
        self.rir_dirs_sim, self.rir_files_sim = self._scan_audio_dirs_weighted(
            rir_dirs_sim, exclude_noise=True, weight_method="uniform"
        )
        # 噪声目录使用用户指定的权重方法
        self.noise_dirs, self.noise_files = self._scan_audio_dirs_weighted(
            noise_dirs, exclude_noise=False, weight_method=self.noise_weight_method
        )

        # 缓存
        self.audio_cache = {}
        self.rir_cache = {}

    def _scan_audio_dirs(self, dirs):
        """
        扫描目录列表中的所有WAV文件。
        
        Args:
            dirs: list, 目录路径列表
            
        Returns:
            list: 所有找到的WAV文件路径
        """
        paths = []
        for d in dirs:
            paths.extend(glob(os.path.join(d, "**/*.wav"), recursive=True))
        return paths

    def _scan_audio_dirs_weighted(self, dir_weights, exclude_noise=False, weight_method="uniform"):
        """
        扫描带权重的音频目录
        
        Args:
            dir_weights: dict, {目录路径: 基础权重}
            exclude_noise: bool, 是否排除文件名包含'noise'的文件
                          （用于RIR目录，避免将噪声文件误当作RIR使用）
            weight_method: str, 权重计算方法
                          - "uniform": 均匀权重，使用用户指定的基础权重
                          - "linear": 线性权重，基础权重 * 文件数量
                          - "sqrt": 平方根权重，基础权重 * sqrt(文件数量)
        Returns:
            dirs: tuple, (目录列表, 归一化权重列表)
            files: dict, {目录路径: [文件路径列表]}
        """
        dirs = []
        weights = []
        files = {}
        file_counts = []  # 用于后续计算权重
        
        for d, base_weight in dir_weights.items():
            paths = glob(os.path.join(d, "**/*.wav"), recursive=True)
            
            # 如果需要排除噪声文件（用于RIR目录）
            if exclude_noise:
                original_count = len(paths)
                paths = [p for p in paths if 'noise' not in os.path.basename(p).lower()]
                if original_count != len(paths):
                    print(f"[INFO] 排除了 {original_count - len(paths)} 个噪声文件")
            
            if paths:  # 只添加有文件的目录
                dirs.append(d)
                file_counts.append(len(paths))
                files[d] = paths
                
                # 根据权重方法计算最终权重
                n = len(paths)
                if weight_method == "linear":
                    final_weight = base_weight * n
                elif weight_method == "sqrt":
                    final_weight = base_weight * np.sqrt(n)
                else:  # uniform
                    final_weight = base_weight
                
                weights.append(final_weight)
                print(f"[INFO] 扫描目录: {d}, 文件数: {n}, "
                      f"基础权重: {base_weight}, 最终权重: {final_weight:.2f} ({weight_method})")
        
        # 归一化权重
        if weights:
            total_weight = sum(weights)
            normalized_weights = [w / total_weight for w in weights]
            # 打印归一化后的采样概率
            print(f"[INFO] 归一化后采样概率: {[f'{w:.1%}' for w in normalized_weights]}")
            weights = normalized_weights
        
        return (dirs, weights), files
    
    def _sample_weighted_file(self, dirs_weights, files_dict):
        """
        按权重采样文件
        Args:
            dirs_weights: tuple, (目录列表, 权重列表)
            files_dict: dict, {目录路径: [文件路径列表]}
        Returns:
            采样的文件路径
        """
        if not dirs_weights[0]:  # 没有目录
            return None
        
        dirs, weights = dirs_weights
        # 按权重选择目录
        selected_dir = random.choices(dirs, weights=weights, k=1)[0]
        # 从选中的目录中随机选择文件
        return random.choice(files_dict[selected_dir])

    def _safe_load_audio(self, path, target_sr):
        """
        安全加载音频：
        1. 优先 soundfile（[方案 C] 原为 torchaudio.load，msadapter 下必失败）
        2. soundfile 出错则 fallback 到 librosa（audioread/ffmpeg，支持更多容器）
        3. 转单声道
        4. 重采样（librosa）
        5. 缓存
        """
        if path in self.audio_cache:
            return self.audio_cache[path]

        if not os.path.exists(path):
            print(f"[WARN] File not found: {path}")
            return None

        wav, sr = None, None

        # [方案 C] 优先 soundfile；原实现优先 torchaudio.load，在 msadapter 下每次都必然
        # 抛 ImportError 再落 fallback，纯属浪费（噪声/RIR 目录动辄成千上万个文件）。
        try:
            # (n_samples, n_channels)
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            data = data.mean(axis=1, keepdims=True)  # 单声道
            wav = torch.from_numpy(np.ascontiguousarray(data.T, dtype=np.float32))  # (1, n_samples)
        except Exception as e:
            try:
                import librosa
                arr, sr = librosa.load(path, sr=None, mono=True, dtype=np.float32)
                wav = torch.from_numpy(np.ascontiguousarray(arr[None, :], dtype=np.float32))
            except Exception as e2:
                print(f"[ERROR] soundfile.read ({e}) and librosa.load also failed for {path}: {e2}")
                return None

        if wav is None or wav.numel() == 0:
            print(f"[WARN] Empty audio file: {path}")
            return None

        # 单声道（多通道输入时取均值）
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)

        # 重采样（[方案 C] librosa 替代 torchaudio.functional.resample）
        if sr != target_sr:
            try:
                wav = self._resample_tensor(wav, sr, target_sr)
            except Exception as e:
                print(f"[WARN] Resample failed for {path}: {e}")
                return None

        wav = wav.to(self.device)
        self.audio_cache[path] = wav
        return wav

    def _plot_rir_energy(self, rir, cumulative_energy, cutoff_idx, title):
        """
        可视化RIR能量分布，用于调试和分析。
        
        Args:
            rir: tensor, 房间脉冲响应 [1, T]
            cumulative_energy: tensor, 累积能量
            cutoff_idx: int, 能量截断点索引
            title: str, 图表标题（通常是RIR文件路径）
        """
        t = torch.arange(rir.size(1)) / self.sample_rate
        fig, axs = plt.subplots(2, 1, figsize=(10, 6))

        axs[0].plot(t, rir[0].numpy())
        axs[0].axvline(cutoff_idx / self.sample_rate,
                       color="red", linestyle="--")
        axs[0].set_title(f"RIR Waveform - {title}")

        norm_cum_energy = cumulative_energy / cumulative_energy[-1]
        axs[1].plot(t, norm_cum_energy.numpy())
        axs[1].axhline(self.rir_energy_threshold,
                       color="green", linestyle="--")
        axs[1].axvline(cutoff_idx / self.sample_rate,
                       color="red", linestyle="--")
        axs[1].set_title("Normalized Cumulative Energy")
        axs[1].set_ylim(0, 1.05)

        plt.tight_layout()
        # plt.show()
        plt.savefig(f"rir_energy_{os.path.basename(title)}.png")

    def _load_random_rir(self, max_pre_delay_ms: float = 5.0):
        """
        随机加载一个RIR（房间脉冲响应）。
        
        处理步骤：
        1. 主峰对齐：找到直达声主峰，截取主峰前 max_pre_delay_ms 毫秒开始的部分
           避免卷积后音频开头出现延迟
        2. L2 归一化
        3. 能量截断：保留指定比例能量，去除过长的尾部
        
        根据概率配置，可能返回：
        - 真实RIR（从真实录音中提取）
        - 模拟RIR（通过算法模拟生成）
        - None（使用Sox效果代替）
        
        Args:
            max_pre_delay_ms: 主峰前保留的最大延迟（毫秒），默认 5ms
        
        Returns:
            tuple: (rir_tensor, rir_type)
                - rir_tensor: RIR张量或None
                - rir_type: "rir" 或 "sox" 或 None
        """
        r = random.random()
        if r < self.prob_real_rir and self.rir_dirs_real[0]:
            rir_path = self._sample_weighted_file(self.rir_dirs_real, self.rir_files_real)
        elif r < self.prob_real_rir + self.prob_sim_rir and self.rir_dirs_sim[0]:
            rir_path = self._sample_weighted_file(self.rir_dirs_sim, self.rir_files_sim)
        else:
            return None, "sox"

        if rir_path is None:
            return None, "sox"

        if rir_path in self.rir_cache:
            return self.rir_cache[rir_path], "rir"

        rir = self._safe_load_audio(rir_path, self.sample_rate)

        if rir is None:
            return None, None
        # print(f"rir_path: {rir_path}, rir_shape: {rir.shape}")

        # 1. 主峰对齐：找到主峰位置，从主峰前一小段开始截取
        # 避免卷积后音频开头出现延迟
        abs_rir = rir.abs().squeeze()
        peak_idx = abs_rir.argmax().item()
        max_pre_samples = int(max_pre_delay_ms * self.sample_rate / 1000)
        start_idx = max(0, peak_idx - max_pre_samples)
        if start_idx > 0:
            rir = rir[:, start_idx:]

        # 2. L2 归一化
        rir = rir / torch.norm(rir, p=2)
        
        # 3. 能量截断
        if rir.size(1) > int(self.sample_rate * 1.0):
            energy = rir.pow(2).sum(dim=0)
            cumulative_energy = torch.cumsum(energy, dim=0)
            total_energy = cumulative_energy[-1]
            cutoff_idx = torch.searchsorted(
                cumulative_energy, total_energy * self.rir_energy_threshold
            ).item()
            extra = int(0.01 * self.sample_rate)
            cutoff_idx = min(cutoff_idx + extra, rir.size(1))

            if self.visualize_rir:
                self._plot_rir_energy(
                    rir, cumulative_energy, cutoff_idx, rir_path)

            rir = rir[:, :cutoff_idx]
            rir = rir / torch.norm(rir, p=2)
            if rir.size(1) > int(self.sample_rate * 1.0):
                rir = rir[:, :int(self.sample_rate * 1.0)]
                print(
                    f"warning: rir is too long, truncated to {rir.size(1)} samples")
        self.rir_cache[rir_path] = rir
        return rir, "rir"

    def _apply_reverb(self, audio):
        """
        为音频添加混响效果。
        
        混响实现方式：
        1. RIR卷积：使用 scipy.signal.fftconvolve（FFT加速，比F.conv1d快100倍以上）
           - mode='full' 保留完整混响尾巴，输出长度 = 音频长 + RIR长 - 1
           - 调用前已在 _load_random_rir 中进行直达声对齐
        2. Sox效果：使用torchaudio的sox_effects添加混响
        
        Args:
            audio: tensor, 输入音频 [1, T]
            
        Returns:
            tensor: 添加混响后的音频，长度可能比输入长（包含混响尾巴）
        """
        rir, rir_type = self._load_random_rir()
        if rir_type == "rir":
            # 转为 numpy 进行 FFT 卷积（比 F.conv1d 快 100 倍以上）
            audio_np = audio.squeeze().cpu().numpy()
            rir_np = rir.squeeze().cpu().numpy()
            
            # FFT 卷积，mode='full' 保留完整混响尾巴
            reverb_audio = scipy.signal.fftconvolve(audio_np, rir_np, mode='full')
            
            # 防止削波：峰值归一化
            max_val = np.max(np.abs(reverb_audio))
            if max_val > 1.0:
                reverb_audio = reverb_audio / max_val * 0.95
            
            # 转回 tensor
            audio = torch.from_numpy(reverb_audio).unsqueeze(0).float().to(audio.device)
        elif rir_type == "sox":
            effects = [
                [
                    "reverb",
                    str(random.randint(30, 70)),
                    str(random.randint(30, 70)),
                    str(random.randint(50, 100))
                ]
            ]
            audio, _ = torchaudio.sox_effects.apply_effects_tensor(
                audio, self.sample_rate, effects
            )
            # sox reverb 可能输出双声道，转回单声道
            if audio.size(0) > 1:
                audio = audio.mean(dim=0, keepdim=True)
        return audio

    def _sample_snr_db(self):
        """
        采样一个SNR值（信噪比，单位dB）。
        
        Returns:
            float: 采样得到的SNR值
        """
        if self.snr_distribution is None:
            return random.uniform(*self.snr_db_range)
        else:
            return self.snr_distribution(*self.snr_db_range)
    
    def _compute_rms(self, audio):
        """
        计算音频的RMS（均方根）功率。
        
        RMS = sqrt(mean(x^2))，是功率的度量，不受音频长度影响。
        相比L2范数，RMS更适合用于计算不同长度音频的SNR。
        
        Args:
            audio: tensor, 输入音频
            
        Returns:
            tensor: RMS值（标量）
        """
        return (audio ** 2).mean().sqrt()

    def _apply_noise(self, audio):
        """
        应用噪声增强。
        
        增强步骤：
        1. 变速扰动：随机改变音频速度[0.9, 1.0, 1.1]
        2. 静音填充：随机在开头或结尾添加静音
        3. 噪声叠加：随机叠加1-3个噪声，按SNR控制噪声强度
        
        SNR计算使用RMS（均方根），而非L2范数，这样：
        - 不受音频长度影响
        - 对于大部分是静音的音频也能正确计算
        
        Args:
            audio: tensor, 输入音频 [1, T]
        
        Returns:
            tensor: 增强后的音频，长度可能因padding而增加
        """
        if not self.noise_dirs[0]:
            return audio
        
        # 音频变速扰动：随机选择速度比例 [0.9, 1.0, 1.1]
        speed_ratio = random.choice([0.9, 1.0, 1.1])
        if speed_ratio != 1.0:
            try:
                # 使用 sox_effects 的 tempo 效果进行变速（不改变音高）
                effects = [
                    ["tempo", str(speed_ratio)]
                ]
                audio, _ = torchaudio.sox_effects.apply_effects_tensor(
                    audio, self.sample_rate, effects
                )
            except Exception as e:
                # 如果 sox_effects 不可用，使用重采样方法（会改变音高）
                print(f"[WARN] Sox tempo effect failed, using resample instead: {e}, please install sox: apt-get install libsox-dev sox -y")
                try:
                    new_sr = int(self.sample_rate * speed_ratio)
                    audio = torchaudio.functional.resample(audio, self.sample_rate, new_sr)
                    audio = torchaudio.functional.resample(audio, new_sr, self.sample_rate)
                except Exception as e2:
                    print(f"[WARN] Speed perturbation failed: {e2}")
        
        # 随机决定是否 padding 静音（使用类初始化时设置的参数）
        # prob_padding 概率在开头，prob_padding 概率在结尾，剩余概率不 padding
        padding_mode = random.choices(
            ['start', 'end', 'none'],
            weights=[self.prob_padding, self.prob_padding, 1 - 2 * self.prob_padding],
            k=1
        )[0]
        
        # 如果需要 padding，先 padding 静音，后面再加噪声
        if padding_mode in ['start', 'end']:
            # 随机 padding 长度（0.05 到 max_padding_ratio 之间）
            padding_ratio = random.uniform(0.05, self.max_padding_ratio)
            padding_length = int(audio.size(1) * padding_ratio)
            
            # 创建静音 padding
            padding = torch.zeros(1, padding_length, device=audio.device)
            
            if padding_mode == 'start':
                audio = torch.cat([padding, audio], dim=1)
            else:  # 'end'
                audio = torch.cat([audio, padding], dim=1)
        
        # 应用噪声（随机叠加1-3个噪声源）
        num_noises = random.randint(1, 3)
        for _ in range(num_noises):
            snr_db = self._sample_snr_db()
            noise_path = self._sample_weighted_file(self.noise_dirs, self.noise_files)
            if noise_path is None:
                continue
            noise = self._safe_load_audio(noise_path, self.sample_rate)
            if noise is None:
                continue
            
            # 确保噪声足够长（循环填充）
            if noise.size(1) < audio.size(1):
                reps = (audio.size(1) // noise.size(1)) + 1
                noise = noise.repeat(1, reps)
            
            # 从噪声中随机选择一段
            start = random.randint(0, noise.size(1) - audio.size(1))
            noise_seg = noise[:, start:start + audio.size(1)]
            
            # 使用 RMS 计算功率（比 L2 范数更准确，不受长度影响）
            # RMS = sqrt(mean(x^2))
            audio_rms = self._compute_rms(audio)
            noise_rms = self._compute_rms(noise_seg)
            
            # 避免除零
            if noise_rms == 0:
                continue
            
            # 处理全空信号（静音音频）的情况
            # 如果音频为全静音，使用配置的参考功率来计算噪声缩放
            if audio_rms < 1e-6:  # 接近零，视为静音
                # 对于静音音频，使用 silence_reference_rms 作为参考
                # 这样噪声会以 silence_reference_rms / 10^(SNR_db/20) 的 RMS 被添加
                audio_rms = self.silence_reference_rms
            
            # 根据目标 SNR 计算噪声缩放因子
            # SNR_db = 20 * log10(audio_rms / scaled_noise_rms)
            # scaled_noise_rms = audio_rms / 10^(SNR_db/20)
            # scale = scaled_noise_rms / noise_rms = audio_rms / (10^(SNR_db/20) * noise_rms)
            scale = audio_rms / (10 ** (snr_db / 20) * noise_rms)
            audio = audio + scale * noise_seg
        
        return audio

    # ------------------------------------------------------------------
    # [data-audio migration — 方案 C] torchaudio I/O 的 librosa/soundfile 等价实现
    #
    # 背景：本类的 __call__ 是**必经热路径**——packer._process_audio_content 只要样本
    # 的 usage 带 'audio_aug' 标记就会调用它（见 packer.py:740），与 prob_reverb /
    # prob_noise 无关。而 __call__ 一进来就 torchaudio.load 读字节、结束时
    # torchaudio.save 写字节，msadapter 下经惰性代理直接抛 ImportError，导致这类样本
    # 全部被 packer 静默跳过（实测 aishell-2 等数据集 165 次命中、拉不出 batch）。
    #
    # 注：docs/MiniCPM-O之torchaudio与msadapter阻塞分析.md §5.5 把本文件判为
    # 「取决于增强开关，目前 reverb 已关」，该判断不准确——关概率并不能避免这里的
    # load/save 被调用。故按该文档方案 C 的既定思路（"用 librosa/soundfile 等价替换"）
    # 把这三处**纯 I/O**换掉。只换 I/O，不动任何增强信号处理语义。
    #
    # 数值口径：
    #   - torchaudio.load 与 sf.read(dtype="float32") 都把整数 PCM 归一化到 [-1,1]，
    #     且都返回原始采样率，等价。
    #   - torchaudio.save(..., format="wav") 默认 PCM_16；sf.write 显式 subtype
    #     ="PCM_16" 对齐。
    #   - 重采样：torchaudio.functional.resample 用带 Kaiser 窗的 sinc 插值，
    #     librosa.resample 默认 soxr_hq。两者都是高质量重采样，但**数值不逐点相同**；
    #     这条路径属数据增强（本身含随机变速/加噪），不参与精度对齐口径。
    # ------------------------------------------------------------------
    @staticmethod
    def _load_audio_bytes(audio_bytes):
        """bytes → (Tensor[C, T] float32, sr)。替代 torchaudio.load(io.BytesIO(...))。"""
        buf = io.BytesIO(audio_bytes)
        try:
            data, sr = sf.read(buf, dtype="float32", always_2d=True)  # (T, C)
            arr = data.T                                             # → (C, T)
        except Exception:
            # 非 soundfile 原生支持的容器（如部分 mp3）→ 回落 librosa（audioread/ffmpeg）
            import librosa
            buf.seek(0)
            arr, sr = librosa.load(buf, sr=None, mono=False, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), int(sr)

    @staticmethod
    def _resample_tensor(audio, orig_sr, target_sr):
        """Tensor[C, T] 重采样。替代 torchaudio.functional.resample。"""
        if int(orig_sr) == int(target_sr):
            return audio
        import librosa
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        out = librosa.resample(
            np.ascontiguousarray(arr, dtype=np.float32),
            orig_sr=int(orig_sr),
            target_sr=int(target_sr),
        )  # 多维时沿最后一轴（时间轴）重采样，保持 (C, T)
        return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))

    @staticmethod
    def _tensor_to_wav_bytes(audio_tensor, sample_rate):
        """Tensor[C, T] → WAV bytes(PCM_16)。替代 torchaudio.save(buffer, ...)。"""
        arr = (audio_tensor.detach().cpu().numpy()
               if hasattr(audio_tensor, "detach") else np.asarray(audio_tensor))
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.T          # (C, T) → soundfile 期望的 (T, C)
        buffer = io.BytesIO()
        sf.write(buffer, arr, int(sample_rate), format="WAV", subtype="PCM_16")
        buffer.seek(0)
        try:
            return buffer.read()
        finally:
            buffer.close()

    def __call__(self, audio_bytes, return_bytes=True):
        """
        对音频进行数据增强。
        
        增强流程：
        1. 加载音频并转换为单声道、重采样到目标采样率
        2. 按概率应用混响效果
        3. 按概率应用噪声增强（包含变速、填充、噪声叠加）
        
        Args:
            audio_bytes: bytes, 输入音频的字节数据
            return_bytes: bool, 是否返回字节格式
                          True: 返回WAV格式的字节数据
                          False: 返回torch.Tensor
        
        Returns:
            bytes 或 tensor: 增强后的音频
        """
        # 从 bytes 加载主音频（方案 C：soundfile/librosa 替代 torchaudio.load）
        audio, sr = self._load_audio_bytes(audio_bytes)
        if audio.size(0) > 1:
            audio = audio.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            audio = self._resample_tensor(audio, sr, self.sample_rate)

        audio = audio.to(self.device)

        # print(f"audio shape: {audio.shape}")
        # 加混响
        if random.random() < self.prob_reverb:
            audio = self._apply_reverb(audio)
        # print(f"audio shape after reverb: {audio.shape}")
        # 加噪声
        if random.random() < self.prob_noise:
            audio = self._apply_noise(audio)
        # print(f"audio shape after noise: {audio.shape}")

        if return_bytes:
            audio_tensor = audio.cpu()

            # 保存为 WAV bytes（方案 C：soundfile 替代 torchaudio.save）
            return self._tensor_to_wav_bytes(audio_tensor, self.sample_rate)
        else:
            return audio

    def plot_before_after(self, audio_bytes, filename="audio_aug_cmp.png"):
        """
        可视化增强前后的音频波形对比。
        
        生成包含两个子图的对比图：
        - 上图：原始音频波形
        - 下图：增强后音频波形
        
        结果保存到 filename 文件。
        
        Args:
            audio_bytes: bytes, 输入音频的字节数据
            filename: str, 保存文件名
        """
        # 原始音频
        audio, sr = torchaudio.load(io.BytesIO(audio_bytes))
        if sr != self.sample_rate:
            audio = torchaudio.functional.resample(audio, sr, self.sample_rate)
        audio = audio.mean(dim=0).unsqueeze(0)  # 单声道

        # 增强后的音频（返回 tensor 而不是 bytes）
        aug_audio = self(audio_bytes, return_bytes=False)
        if aug_audio.dim() > 1 and aug_audio.size(0) > 1:
            aug_audio = aug_audio.mean(dim=0).unsqueeze(0)  # 单声道

        # 转 numpy
        audio_np = audio.squeeze(0).cpu().numpy()
        aug_np = aug_audio.squeeze(0).cpu().numpy()

        # 绘图
        plt.figure(figsize=(12, 5))
        plt.subplot(2, 1, 1)
        plt.plot(audio_np)
        plt.title("Original Audio")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.grid(True)

        plt.subplot(2, 1, 2)
        plt.plot(aug_np)
        plt.title("Augmented Audio")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.grid(True)

        plt.tight_layout()
        # plt.show()
        plt.savefig(filename)


if __name__ == "__main__":
    import time
    augmentor = AudioAugmentor(
        snr_db_range=(0, 0),
        snr_distribution=None,
        prob_real_rir=0,
        prob_sim_rir=0,
        prob_noise=1.0,
        prob_reverb=0,
        rir_energy_threshold=0.98,
        visualize_rir=False
    )

    # Test case 1: 全静音音频
    import numpy as np
    array = np.zeros(16000*5).astype(np.float32)
    
    # 将 numpy array 写入 BytesIO 作为 audio_bytes
    buffer = io.BytesIO()
    sf.write(buffer, array, 16000, format='WAV')
    buffer.seek(0)
    silence_audio_bytes = buffer.read()
    
    # 可视化原始音频和增强后音频的对比
    augmentor.plot_before_after(silence_audio_bytes, "silence_aug_audio_cmp.png")
    
    # 获取增强后的音频 tensor 并保存
    aug_audio_tensor = augmentor(silence_audio_bytes, return_bytes=False)
    torchaudio.save("silence_aug_audio.wav", aug_audio_tensor.cpu(), 16000)

    # Test case 2: 正常音频
    with open("/user/guijiancheng/work/AudioEvals/aishell-1/test/S0764/BAC009S0764W0121.wav", "rb") as f:
        normal_audio_bytes = f.read()
    # 可视化原始音频和增强后音频的对比
    augmentor.plot_before_after(normal_audio_bytes, "normal_aug_audio_cmp.png")
    
    # 获取增强后的音频 tensor 并保存
    aug_audio_tensor = augmentor(normal_audio_bytes, return_bytes=False)
    torchaudio.save("normal_aug_audio.wav", aug_audio_tensor.cpu(), 16000)


    # Test case 3: 静音音频 + 正常音频
    y, sr = sf.read('/user/guijiancheng/work/AudioEvals/aishell-1/test/S0764/BAC009S0764W0121.wav')
    y = np.concatenate([array, y])
    buffer = io.BytesIO()
    sf.write(buffer, y, 16000, format='WAV')
    buffer.seek(0)
    audio_bytes = buffer.read()

    # 可视化原始音频和增强后音频的对比
    augmentor.plot_before_after(audio_bytes, "silence_normal_aug_audio_cmp.png")
    # 获取增强后的音频 tensor 并保存
    aug_audio_tensor = augmentor(audio_bytes, return_bytes=False)
    torchaudio.save("silence_normal_aug_audio.wav", aug_audio_tensor.cpu(), 16000)