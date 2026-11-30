"""
权重调整器：解决小数据集在分布式场景下的权重配比偏差问题

问题背景：
    当数据集行数 < world_size 时，只有部分 rank 能看到该数据集。
    这导致实际全局采样比例偏离用户配置的权重比例。

核心结论：
    1. 非小数据集（行数 >= world_size）之间的比例自动保持一致，不需要调整
    2. 只需要调整小数据集的权重
    3. 多个小数据集之间会相互影响，需要联立方程求解

本模块提供：
    1. 问题抽象：WeightAdjustmentProblem
    2. 近似解：approximate_solution（简单，适用于小占比数据集）
    3. 精确解：exact_solution（数值求解，适用于任意情况）

使用示例：
    problem = WeightAdjustmentProblem(
        large_weight=1.0,
        small_datasets=[
            SmallDatasetInfo(expected_weight=0.1, num_rows=100),
            SmallDatasetInfo(expected_weight=0.05, num_rows=50),
        ],
        world_size=200,
    )
    
    # 近似解
    approx = problem.approximate_solution()
    
    # 精确解
    exact = problem.exact_solution()
    
    # 验证
    actual_ratios = problem.compute_actual_ratios(exact.adjusted_weights)

Copyright (c) 2025
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import logging

import numpy as np
from scipy.optimize import fsolve, minimize

logger = logging.getLogger(__name__)


@dataclass
class SmallDatasetInfo:
    """小数据集信息
    
    Attributes:
        expected_weight: 用户期望的权重
        num_rows: 数据集行数（必须小于 world_size）
    """
    expected_weight: float
    num_rows: int
    
    def __post_init__(self):
        if self.expected_weight <= 0:
            raise ValueError(f"expected_weight must be positive, got {self.expected_weight}")
        if self.num_rows <= 0:
            raise ValueError(f"num_rows must be positive, got {self.num_rows}")


@dataclass
class AdjustmentResult:
    """权重调整结果
    
    Attributes:
        adjusted_weights: 调整后的权重列表（与输入小数据集顺序对应）
        expected_ratios: 期望的全局比例
        actual_ratios: 使用调整后权重的实际全局比例
        original_actual_ratios: 使用原始权重的实际全局比例（调整前会是什么）
        is_feasible: 是否可行（期望比例是否在可达范围内）
        method: 使用的求解方法
        error: 实际比例与期望比例的误差（L2 范数）
    """
    adjusted_weights: List[float]
    expected_ratios: List[float]
    actual_ratios: List[float]
    original_actual_ratios: List[float]  # 原始配置下的实际比例
    is_feasible: bool
    method: str
    error: float


class WeightAdjustmentProblem:
    """权重调整问题
    
    将所有非小数据集视为一个整体（大数据集），
    求解小数据集的调整权重，使全局比例符合期望。
    
    Attributes:
        large_weight: 大数据集的权重（所有非小数据集权重之和）
        small_datasets: 小数据集列表
        world_size: 分布式训练的 world_size
    """
    
    def __init__(
        self,
        large_weight: float,
        small_datasets: List[SmallDatasetInfo],
        world_size: int,
    ):
        """
        Args:
            large_weight: 大数据集的权重（所有行数 >= world_size 的数据集权重之和）
            small_datasets: 小数据集列表（行数 < world_size）
            world_size: 分布式训练的 world_size
        
        Raises:
            ValueError: 参数不合法
        """
        if large_weight < 0:
            raise ValueError(f"large_weight must be non-negative, got {large_weight}")
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        
        self.large_weight = large_weight
        self.small_datasets = small_datasets
        self.world_size = world_size
        
        # 验证小数据集
        for i, ds in enumerate(small_datasets):
            if ds.num_rows >= world_size:
                raise ValueError(
                    f"small_datasets[{i}].num_rows ({ds.num_rows}) must be < world_size ({world_size})"
                )
        
        # 预计算期望比例
        total_weight = large_weight + sum(ds.expected_weight for ds in small_datasets)
        self._expected_ratios = [ds.expected_weight / total_weight for ds in small_datasets]
        self._large_expected_ratio = large_weight / total_weight
        
        # 预计算可见 rank 比例
        self._visibility_ratios = [ds.num_rows / world_size for ds in small_datasets]
    
    @property
    def num_small_datasets(self) -> int:
        """小数据集数量"""
        return len(self.small_datasets)
    
    @property
    def expected_ratios(self) -> List[float]:
        """小数据集的期望全局比例"""
        return self._expected_ratios.copy()
    
    def check_feasibility(self) -> Tuple[bool, List[str]]:
        """检查问题是否可行
        
        可行条件：每个小数据集的期望比例 < 可见 rank 比例
        
        Returns:
            (is_feasible, error_messages)
        """
        errors = []
        for i, (ds, target, visibility) in enumerate(zip(
            self.small_datasets, self._expected_ratios, self._visibility_ratios
        )):
            if target >= visibility:
                errors.append(
                    f"Dataset {i}: expected_ratio ({target:.4f}) >= visibility_ratio ({visibility:.4f}). "
                    f"Max achievable ratio is {visibility:.4f}."
                )
        return len(errors) == 0, errors
    
    def compute_actual_ratios(self, adjusted_weights: List[float]) -> List[float]:
        """计算给定调整权重下的实际全局比例
        
        Args:
            adjusted_weights: 调整后的小数据集权重
        
        Returns:
            每个小数据集的实际全局比例
        """
        if len(adjusted_weights) != self.num_small_datasets:
            raise ValueError(
                f"adjusted_weights length ({len(adjusted_weights)}) != "
                f"num_small_datasets ({self.num_small_datasets})"
            )
        
        W = self.large_weight
        K = self.world_size
        m = self.num_small_datasets
        
        # 按行数从大到小排序，获取索引
        indexed = [(i, self.small_datasets[i].num_rows) for i in range(m)]
        indexed.sort(key=lambda x: -x[1])  # 按 num_rows 降序
        
        # 构建区间边界
        # 区间：[0, r_m), [r_m, r_{m-1}), ..., [r_1, K)
        # 其中 r_i 是第 i 大的行数
        boundaries = [0]
        for _, r in indexed:
            if r not in boundaries:
                boundaries.append(r)
        boundaries.append(K)
        boundaries = sorted(set(boundaries))
        
        # 每个小数据集的累计采样量
        actual = [0.0] * m
        
        for j in range(len(boundaries) - 1):
            left = boundaries[j]
            right = boundaries[j + 1]
            if left >= right:
                continue
            
            interval_size = right - left
            
            # 该区间可见的小数据集：num_rows > left 的
            visible_indices = [i for i in range(m) if self.small_datasets[i].num_rows > left]
            
            if not visible_indices:
                # 该区间只有大数据集可见
                continue
            
            # 分母 = W + 可见小数据集的调整权重之和
            denom = W + sum(adjusted_weights[i] for i in visible_indices)
            
            # 累加每个可见小数据集的采样量
            for i in visible_indices:
                actual[i] += interval_size * adjusted_weights[i] / denom
        
        # 归一化为比例
        return [a / K for a in actual]
    
    def approximate_solution(self) -> AdjustmentResult:
        """近似解：每个小数据集独立调整
        
        公式：adjusted_weight = expected_weight × (world_size / num_rows)
        
        适用条件：
            - 小数据集期望比例较小（< 20%）
            - 多个小数据集相互影响可忽略
        
        Returns:
            调整结果
        """
        # 原始权重
        original_weights = [ds.expected_weight for ds in self.small_datasets]
        original_actual = self.compute_actual_ratios(original_weights)
        
        # 调整后权重
        adjusted = []
        for ds in self.small_datasets:
            factor = self.world_size / ds.num_rows
            adjusted.append(ds.expected_weight * factor)
        
        actual = self.compute_actual_ratios(adjusted)
        error = np.linalg.norm(np.array(actual) - np.array(self._expected_ratios))
        
        is_feasible, _ = self.check_feasibility()
        
        return AdjustmentResult(
            adjusted_weights=adjusted,
            expected_ratios=self._expected_ratios.copy(),
            actual_ratios=actual,
            original_actual_ratios=original_actual,
            is_feasible=is_feasible,
            method="approximate",
            error=float(error),
        )
    
    def exact_solution(self, max_iter: int = 100, tol: float = 1e-8) -> AdjustmentResult:
        """精确解：数值求解联立方程组
        
        使用 scipy.optimize.fsolve 求解非线性方程组：
            actual_ratio_i(w') = expected_ratio_i, for all i
        
        Args:
            max_iter: 最大迭代次数
            tol: 收敛容差
        
        Returns:
            调整结果
        """
        is_feasible, errors = self.check_feasibility()
        if not is_feasible:
            logger.warning(f"Problem is infeasible: {errors}")
            # 仍然尝试求解，返回最接近的结果
        
        m = self.num_small_datasets
        if m == 0:
            return AdjustmentResult(
                adjusted_weights=[],
                expected_ratios=[],
                actual_ratios=[],
                original_actual_ratios=[],
                is_feasible=True,
                method="exact",
                error=0.0,
            )
        
        # 原始权重下的实际比例
        original_weights = [ds.expected_weight for ds in self.small_datasets]
        original_actual = self.compute_actual_ratios(original_weights)
        
        # 初始猜测：使用近似解
        approx = self.approximate_solution()
        initial_guess = np.array(approx.adjusted_weights)
        
        # 目标函数：实际比例 - 期望比例
        def equations(w_primes):
            # 确保权重为正
            w_primes = np.maximum(w_primes, 1e-10)
            actual = self.compute_actual_ratios(list(w_primes))
            return [actual[i] - self._expected_ratios[i] for i in range(m)]
        
        # 求解
        try:
            solution, info, ier, mesg = fsolve(
                equations, 
                initial_guess, 
                full_output=True,
                maxfev=max_iter * m,
                xtol=tol,
            )
            
            # 确保权重为正
            solution = np.maximum(solution, 1e-10)
            
            actual = self.compute_actual_ratios(list(solution))
            error = np.linalg.norm(np.array(actual) - np.array(self._expected_ratios))
            
            return AdjustmentResult(
                adjusted_weights=list(solution),
                expected_ratios=self._expected_ratios.copy(),
                actual_ratios=actual,
                original_actual_ratios=original_actual,
                is_feasible=is_feasible and error < 0.01,
                method="exact_fsolve",
                error=float(error),
            )
        except Exception as e:
            logger.warning(f"fsolve failed: {e}, falling back to minimize")
            return self._minimize_solution(initial_guess, original_actual, max_iter, tol)
    
    def _minimize_solution(
        self, 
        initial_guess: np.ndarray,
        original_actual: List[float],
        max_iter: int, 
        tol: float
    ) -> AdjustmentResult:
        """使用最小化方法求解"""
        m = self.num_small_datasets
        
        def loss(w_primes):
            w_primes = np.maximum(w_primes, 1e-10)
            actual = self.compute_actual_ratios(list(w_primes))
            return sum((actual[i] - self._expected_ratios[i])**2 for i in range(m))
        
        # 约束：权重 > 0
        bounds = [(1e-10, None) for _ in range(m)]
        
        result = minimize(
            loss, 
            initial_guess, 
            bounds=bounds, 
            method='L-BFGS-B',
            options={'maxiter': max_iter, 'ftol': tol},
        )
        
        solution = np.maximum(result.x, 1e-10)
        actual = self.compute_actual_ratios(list(solution))
        error = np.linalg.norm(np.array(actual) - np.array(self._expected_ratios))
        
        is_feasible, _ = self.check_feasibility()
        
        return AdjustmentResult(
            adjusted_weights=list(solution),
            expected_ratios=self._expected_ratios.copy(),
            actual_ratios=actual,
            original_actual_ratios=original_actual,
            is_feasible=is_feasible and error < 0.01,
            method="exact_minimize",
            error=float(error),
        )
    
    def single_small_dataset_exact(self) -> Optional[float]:
        """单个小数据集的精确解析解
        
        当只有一个小数据集时，可以用解析公式：
            w' = K × W × w / [r × (W + w) - K × w]
        
        其中：
            K = world_size
            W = large_weight
            w = expected_weight
            r = num_rows
        
        Returns:
            调整后的权重，如果不可行返回 None
        """
        if self.num_small_datasets != 1:
            raise ValueError("This method only works for single small dataset")
        
        ds = self.small_datasets[0]
        K = self.world_size
        W = self.large_weight
        w = ds.expected_weight
        r = ds.num_rows
        
        # 分母
        denom = r * (W + w) - K * w
        
        if denom <= 0:
            # 不可行
            return None
        
        return K * W * w / denom


def adjust_weights_for_small_datasets(
    dataset_weights: List[float],
    dataset_rows: List[int],
    world_size: int,
    method: str = "exact",
) -> Tuple[List[float], AdjustmentResult]:
    """便捷函数：调整小数据集的权重
    
    Args:
        dataset_weights: 所有数据集的期望权重
        dataset_rows: 所有数据集的行数
        world_size: world_size
        method: "exact" 或 "approximate"
    
    Returns:
        (adjusted_weights, result)
        adjusted_weights: 调整后的权重（与输入顺序对应）
        result: 详细的调整结果（仅包含小数据集信息）
    """
    if len(dataset_weights) != len(dataset_rows):
        raise ValueError("dataset_weights and dataset_rows must have same length")
    
    n = len(dataset_weights)
    
    # 分离大数据集和小数据集
    large_indices = []
    small_indices = []
    
    for i in range(n):
        if dataset_rows[i] >= world_size:
            large_indices.append(i)
        else:
            small_indices.append(i)
    
    # 如果没有小数据集，无需调整
    if not small_indices:
        return dataset_weights.copy(), AdjustmentResult(
            adjusted_weights=[],
            expected_ratios=[],
            actual_ratios=[],
            original_actual_ratios=[],
            is_feasible=True,
            method="no_adjustment_needed",
            error=0.0,
        )
    
    # 计算大数据集权重之和
    large_weight = sum(dataset_weights[i] for i in large_indices)
    
    # 构建小数据集信息
    small_datasets = [
        SmallDatasetInfo(
            expected_weight=dataset_weights[i],
            num_rows=dataset_rows[i],
        )
        for i in small_indices
    ]
    
    # 构建问题
    problem = WeightAdjustmentProblem(
        large_weight=large_weight,
        small_datasets=small_datasets,
        world_size=world_size,
    )
    
    # 求解
    if method == "exact":
        result = problem.exact_solution()
    elif method == "approximate":
        result = problem.approximate_solution()
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # 构建调整后的权重列表
    adjusted = dataset_weights.copy()
    for j, i in enumerate(small_indices):
        adjusted[i] = result.adjusted_weights[j]
    
    return adjusted, result


if __name__ == "__main__":
    """
    示例：100 个大数据集 + 100 个小数据集
    
    运行方式：
        cd /user/sunweiyue/lib/modelbest-audio-dataset
        PYTHONPATH=. .venv/base/bin/python modelbest_audio_dataset/core/dataloader/weight_adjuster.py
    """
    import time
    
    print("=" * 70)
    print("权重调整器示例：100 个大数据集 + 100 个小数据集")
    print("=" * 70)
    
    # 配置
    num_large = 100  # 大数据集数量
    num_small = 100  # 小数据集数量
    world_size = 400
    
    np.random.seed(42)
    
    # 构建数据集配置
    weights = []
    rows = []
    
    # 大数据集：行数 >= world_size
    print(f"\n构建 {num_large} 个大数据集（行数 >= {world_size}）...")
    for i in range(num_large):
        w = np.random.uniform(0.1, 1.0)
        r = np.random.randint(world_size, world_size * 10)
        weights.append(w)
        rows.append(r)
    
    # 小数据集：行数 < world_size
    print(f"构建 {num_small} 个小数据集（行数 < {world_size}）...")
    for i in range(num_small):
        w = np.random.uniform(0.01, 0.1)
        r = np.random.randint(10, world_size)
        weights.append(w)
        rows.append(r)
    
    print(f"\n总数据集数: {len(weights)}")
    print(f"World size: {world_size}")
    
    # 显示部分数据集信息
    print("\n" + "-" * 70)
    print("部分数据集信息（前 5 个大 + 前 5 个小）：")
    print(f"{'类型':>6} | {'序号':>4} | {'权重':>8} | {'行数':>8}")
    print("-" * 40)
    for i in range(5):
        print(f"{'大':>6} | {i:>4} | {weights[i]:>8.4f} | {rows[i]:>8}")
    for i in range(num_large, num_large + 5):
        print(f"{'小':>6} | {i:>4} | {weights[i]:>8.4f} | {rows[i]:>8}")
    
    # 测试近似解
    print("\n" + "=" * 70)
    print("方法 1：近似解")
    print("=" * 70)
    
    start = time.perf_counter()
    adjusted_approx, result_approx = adjust_weights_for_small_datasets(
        weights, rows, world_size, method="approximate"
    )
    approx_time = time.perf_counter() - start
    
    print(f"计算时间: {approx_time*1000:.2f} ms")
    print(f"L2 误差: {result_approx.error:.6f}")
    
    # 测试精确解
    print("\n" + "=" * 70)
    print("方法 2：精确解（数值求解）")
    print("=" * 70)
    
    start = time.perf_counter()
    adjusted_exact, result_exact = adjust_weights_for_small_datasets(
        weights, rows, world_size, method="exact"
    )
    exact_time = time.perf_counter() - start
    
    print(f"计算时间: {exact_time*1000:.2f} ms")
    print(f"L2 误差: {result_exact.error:.6f}")
    print(f"求解方法: {result_exact.method}")
    
    # 对比结果
    print("\n" + "=" * 70)
    print("对比：调整前后的权重（前 5 个小数据集）")
    print("=" * 70)
    print(f"{'序号':>4} | {'原始权重':>10} | {'近似调整':>10} | {'精确调整':>10} | {'调整倍数':>10}")
    print("-" * 60)
    
    for i in range(num_large, num_large + 5):
        orig = weights[i]
        approx_w = adjusted_approx[i]
        exact_w = adjusted_exact[i]
        factor = exact_w / orig
        print(f"{i:>4} | {orig:>10.4f} | {approx_w:>10.4f} | {exact_w:>10.4f} | {factor:>10.2f}x")
    
    # 验证实际比例
    print("\n" + "=" * 70)
    print("验证：期望比例 vs 实际比例（前 5 个小数据集）")
    print("=" * 70)
    print(f"{'序号':>4} | {'期望比例':>12} | {'近似实际':>12} | {'精确实际':>12}")
    print("-" * 55)
    
    for i in range(5):
        exp = result_exact.expected_ratios[i]
        approx_act = result_approx.actual_ratios[i]
        exact_act = result_exact.actual_ratios[i]
        print(f"{i:>4} | {exp:>12.6f} | {approx_act:>12.6f} | {exact_act:>12.6f}")
    
    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print(f"""
配置：
  - 大数据集: {num_large} 个
  - 小数据集: {num_small} 个
  - World size: {world_size}

性能：
  - 近似解: {approx_time*1000:.2f} ms
  - 精确解: {exact_time*1000:.2f} ms

精度：
  - 近似解 L2 误差: {result_approx.error:.6f}
  - 精确解 L2 误差: {result_exact.error:.6f}

建议：
  - 如果配比精度重要，使用精确解
  - 如果计算时间敏感且配比容忍偏差，使用近似解
""")

