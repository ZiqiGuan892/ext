from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Generic,
    List,
    Tuple,
    Type,
    TypeVar,
    get_args,
    get_origin,
)
from modelbest_audio_dataset.utils.audio.internal.benchmark.config_schema import ImplementationPerformance

T_Input = TypeVar("T_Input")
T_Output = TypeVar("T_Output")

# The global registry for all operator classes is defined here.
ALL_OPERATORS: List[Type["ProcessOperator"]] = []


def add_impl(func: Callable) -> Callable:
    """
    一个装饰器，用于标记一个方法是算子的具体实现。
    """
    setattr(func, "_is_an_implementation", True)
    return func


class OperatorMeta(type):
    """
    ProcessOperator 的元类，负责在类创建时发现并验证实现。
    """

    def __new__(
        mcs, name: str, bases: Tuple[Type, ...], attrs: Dict[str, Any]
    ) -> "OperatorMeta":
        implementations: List[Callable] = []

        # --- Find T_Input and T_Output from Generic base ---
        t_input = None
        t_output = None
        # Find the direct Generic subclass to get T_Input and T_Output
        for base in bases:
            origin = get_origin(base)
            if origin and issubclass(origin, Generic):
                args = get_args(base)
                if len(args) == 2:
                    t_input, t_output = args
                    break

        for attr_name, attr_value in attrs.items():
            if hasattr(attr_value, "_is_an_implementation"):
                # --- Type Validation ---
                if t_input and t_output:
                    sig = inspect.signature(attr_value)
                    params = list(sig.parameters.values())
                    # Expects (self, source: T_Input, **kwargs)
                    if len(params) < 2 or params[1].annotation != t_input:
                        raise TypeError(
                            f"Implementation '{attr_name}' in '{name}' has an invalid input type. "
                            f"Expected '{t_input.__name__}', but got '{params[1].annotation.__name__}'."
                        )
                    if sig.return_annotation != t_output:
                        raise TypeError(
                            f"Implementation '{attr_name}' in '{name}' has an invalid return type. "
                            f"Expected '{t_output.__name__}', but got '{sig.return_annotation.__name__}'."
                        )
                implementations.append(attr_value)

        attrs["_implementations"] = implementations
        return super().__new__(mcs, name, bases, attrs)


class ProcessOperator(Generic[T_Input, T_Output], metaclass=OperatorMeta):
    """
    所有算子的抽象基类。
    """

    _implementations: ClassVar[List[Callable]]
    _benchmark_data: ClassVar[Dict[str, ImplementationPerformance]] = {}

    def __init_subclass__(cls, **kwargs):
        """确保每个子类都有自己独立的成本字典。"""
        super().__init_subclass__(**kwargs)
        cls._benchmark_data = {}
        # Register the concrete operator class itself to the global list
        if not inspect.isabstract(cls):
            ALL_OPERATORS.append(cls)

    @classmethod
    def load_benchmark_data(cls, data: Dict[str, ImplementationPerformance]):
        """加载此算子的 benchmark 成本数据。"""
        cls._benchmark_data = data

    def get_best_implementation_for_context(self, **context) -> Callable:
        """根据运行时上下文，通过查找或预测返回最优的实现方法。"""
        if not self._implementations:
            raise NotImplementedError(
                f"No implementations found for operator {self.__class__.__name__}"
            )

        if not self._benchmark_data:
            # 如果没有 benchmark 数据，返回第一个默认实现
            return self._implementations[0]

        best_impl_name = None
        min_predicted_cost = float("inf")

        for impl_func in self._implementations:
            impl_name = impl_func.__name__
            impl_performance = self._benchmark_data.get(impl_name)

            if not impl_performance or not impl_performance.performance_points:
                continue

            # --- 预测成本 ---
            # 初期简化实现：使用最近邻算法预测成本
            # 未来可以替换为多维插值或回归模型
            closest_point_dist = float("inf")
            predicted_cost = float("inf")

            for point in impl_performance.performance_points:
                # 计算上下文之间的欧几里得距离（简化版）
                dist = 0
                for key, value in context.items():
                    if key in point.context:
                        dist += (value - point.context[key]) ** 2
                dist = dist ** 0.5

                if dist < closest_point_dist:
                    closest_point_dist = dist
                    predicted_cost = point.cost

            if predicted_cost < min_predicted_cost:
                min_predicted_cost = predicted_cost
                best_impl_name = impl_name

        if best_impl_name:
            # 返回函数本身，而不是绑定方法
            return getattr(self.__class__, best_impl_name)
        else:
            # 如果所有实现都没有匹配的 benchmark 数据，返回默认
            return self._implementations[0]

    def execute(self, source: T_Input, **kwargs) -> T_Output:
        """自动选择最优实现并执行。"""
        context = kwargs.pop('context', {})
        best_impl_func = self.get_best_implementation_for_context(**context)
        # 将 self 作为第一个参数传递
        return best_impl_func(self, source, **kwargs)

    @abstractmethod
    def __call__(self, source: T_Input, **kwargs) -> T_Output:
        """
        这个方法主要用于类型提示和结构定义。
        实际的执行将通过 execute() -> get_best_implementation() 进行。
        子类不需要实现此方法。
        """
        # This will be dynamically dispatched, but we define it for type hints
        # and ABC compliance.
        raise NotImplementedError("This method should not be called directly.")
