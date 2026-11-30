from __future__ import annotations
from pydantic import BaseModel, Field, model_validator, RootModel, model_serializer
from typing import Union, ClassVar, Set, Any, Dict, Annotated, Type, Callable, get_type_hints, get_origin, get_args
from typing_extensions import Self
import json
import functools


class MagicRange(BaseModel):
    """
    表示一个范围，可以是整数范围，也可以是比例范围
    1. 整数范围: start, end
    2. 比例范围: ratio_numerator_start, ratio_numerator_end, ratio_denominator
    表示使用 [ratio_numerator_start / ratio_denominator * total_num, ratio_numerator_end / ratio_denominator * total_num] 作为范围
    3. 全部: all
    """
    start: int | None = None
    end: int | None = None
    ratio_numerator_start: float | None = None
    ratio_numerator_end: float | None = None
    ratio_denominator: float | None = None
    total_num: int | None = None

    # 添加模型配置以支持从字符串解析
    model_config = {
        "arbitrary_types_allowed": True,
        # 添加自定义JSON编解码器
        "json_schema_extra": {
            "examples": ["10 20", "0.1 0.2 1", "all"]
        }
    }

    def __repr__(self) -> str:
        if self.start is not None and self.end is not None:
            return f"MagicRange[{self.start} to {self.end}]"
        elif self.ratio_numerator_start is not None and self.ratio_numerator_end is not None and self.ratio_denominator is not None:
            return f"MagicRange[{self.ratio_numerator_start} to {self.ratio_numerator_end} / {self.ratio_denominator}]"
        else:
            return "MagicRange[all]"

    def __str__(self) -> str:
        return self.__repr__()

    @classmethod
    def all(cls) -> Self:
        return cls(ratio_numerator_start=0, ratio_numerator_end=1, ratio_denominator=1)

    @classmethod
    def all_dict(cls) -> dict:
        return {
            "ratio_numerator_start": 0,
            "ratio_numerator_end": 1,
            "ratio_denominator": 1
        }

    @property
    def start_from_ratio(self) -> int | None:
        if self.ratio_numerator_start is not None and \
                self.ratio_numerator_end is not None and \
                self.ratio_denominator is not None and \
                self.total_num is not None:
            return int(self.ratio_numerator_start / self.ratio_denominator * self.total_num)
        return None

    @property
    def safe_start(self) -> int:
        start_from_ratio = self.start_from_ratio
        if start_from_ratio is not None:
            if self.start is not None and self.start != start_from_ratio:
                raise RuntimeError(
                    f"start 和 start_from_ratio 不一致: {self.start} != {start_from_ratio}")
            return start_from_ratio
        elif start_from_ratio is not None:
            return start_from_ratio
        elif self.start is not None:
            return self.start
        else:
            raise RuntimeError("start 和 start_from_ratio 都为空")

    @property
    def end_from_ratio(self) -> int | None:
        if self.ratio_numerator_start is not None and \
                self.ratio_numerator_end is not None and \
                self.ratio_denominator is not None and \
                self.total_num is not None:
            return int(self.ratio_numerator_end / self.ratio_denominator * self.total_num)
        return None

    @property
    def safe_end(self) -> int:
        end_from_ratio = self.end_from_ratio
        if end_from_ratio is not None and self.end is not None:
            if end_from_ratio != self.end:
                raise RuntimeError(
                    f"end 和 end_from_ratio 不一致: {self.end} != {end_from_ratio}")
            return end_from_ratio
        elif end_from_ratio is not None:
            return end_from_ratio
        elif self.end is not None:
            return self.end
        else:
            raise RuntimeError("end 和 end_from_ratio 都为空")

    @model_validator(mode='after')
    def validate_range_values(self) -> 'MagicRange':
        """
        验证范围值的有效性：
        1. 如果设置了ratio_denominator，确保它不为0
        2. 如果同时设置了start和end，确保start <= end
        3. 如果同时设置了比例，确保ratio_numerator_start <= ratio_numerator_end
        4. 确保所有整数值都是非负的
        """
        # 检查分母不为0
        if self.ratio_denominator is not None and self.ratio_denominator == 0:
            raise ValueError("比例分母(ratio_denominator)不能为0")

        # 检查整数范围的顺序
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError(
                f"范围起始值必须小于等于结束值，当前: start={self.start}, end={self.end}")

        # 检查比例范围的顺序
        if (self.ratio_numerator_start is not None
            and self.ratio_numerator_end is not None
                and self.ratio_numerator_start > self.ratio_numerator_end):
            raise ValueError(
                f"比例起始值必须小于等于比例结束值，当前: "
                f"ratio_numerator_start={self.ratio_numerator_start}, "
                f"ratio_numerator_end={self.ratio_numerator_end}"
            )

        # 检查是否所有值都是非负的
        if self.start is not None and self.start < 0:
            raise ValueError(f"开始索引必须是非负数，当前: start={self.start}")

        if self.end is not None and self.end < 0:
            raise ValueError(f"结束索引必须是非负数，当前: end={self.end}")

        if self.ratio_numerator_start is not None and self.ratio_numerator_start < 0:
            raise ValueError(
                f"比例起始值必须是非负数，当前: ratio_numerator_start={self.ratio_numerator_start}")

        if self.ratio_numerator_end is not None and self.ratio_numerator_end < 0:
            raise ValueError(
                f"比例结束值必须是非负数，当前: ratio_numerator_end={self.ratio_numerator_end}")

        if self.ratio_denominator is not None and self.ratio_denominator < 0:
            raise ValueError(
                f"比例分母必须是非负数，当前: ratio_denominator={self.ratio_denominator}")

        if self.total_num is not None and self.total_num < 0:
            raise ValueError(f"总数必须是非负数，当前: total_num={self.total_num}")

        return self

    @model_validator(mode='before')
    @classmethod
    def parse_range_str(cls, data):
        if isinstance(data, dict):
            return data

        # 如果输入是字符串，解析它
        if not isinstance(data, str):
            raise ValueError(f"输入必须是字符串, 而不是{type(data)}, {data}")

        data = data.strip()
        if not data:
            return cls.all_dict()

        # 去除前后空格并分割字符串
        items = [item.strip()
                 for item in data.strip().split() if item.strip()]

        # 没有内容，返回空对象
        if not items:
            raise RuntimeError("?")

        # 单项输入
        if len(items) == 1:
            item = items[0].lower()
            # 检查是否是全部关键字
            if item.lower() == 'all':
                return cls.all_dict()
            else:
                raise ValueError(f"单项输入必须是`all`不限大小写, 而不是{item}")

        # 两项输入 - 解析为 start 和 end
        elif len(items) == 2:
            try:
                start = int(items[0])
                end = int(items[1])

                # 检查非负
                if start < 0 or end < 0:
                    raise ValueError(f"范围值必须是非负整数: [{start}, {end}]")

                return {"start": start, "end": end}
            except ValueError as e:
                if "范围值必须是非负整数" in str(e):
                    raise e
                raise ValueError(f"无法将两项输入解析为整数: {items}")

        # 三项输入 - 解析为比例
        elif len(items) == 3:
            try:
                ratio_start = float(items[0])
                ratio_end = float(items[1])
                ratio_denom = float(items[2])

                # 在解析阶段就检查分母不为0
                if ratio_denom == 0:
                    raise ValueError("比例分母(第三个参数)不能为0")

                # 检查非负
                if ratio_start < 0 or ratio_end < 0 or ratio_denom < 0:
                    raise ValueError(
                        f"比例值必须是非负的: [{ratio_start}, {ratio_end}, {ratio_denom}]")

                return {
                    "ratio_numerator_start": ratio_start,
                    "ratio_numerator_end": ratio_end,
                    "ratio_denominator": ratio_denom
                }
            except ValueError as e:
                if str(e) == "比例分母(第三个参数)不能为0" or "比例值必须是非负的" in str(e):
                    raise e
                raise ValueError(f"无法将三项输入解析为浮点数: {items}")

        else:
            raise ValueError(f"输入项数过多，无法解析: {data}")

    def to_str(self) -> str:
        """
        将MagicRange转换为字符串表示，格式与输入格式一致

        Returns:
            str: MagicRange的字符串表示
        """
        if self.start is not None and self.end is not None:
            return f"{self.start} {self.end}"
        elif self.ratio_numerator_start is not None and self.ratio_numerator_end is not None and self.ratio_denominator is not None:
            return f"{self.ratio_numerator_start} {self.ratio_numerator_end} {self.ratio_denominator}"
        else:
            return "all"

    @model_serializer
    def serialize_model(self) -> str:
        """
        模型序列化器，用于控制对象序列化行为

        Returns:
            str: 对象的字符串表示
        """
        return self.to_str()

    def model_dump_json(self, **kwargs) -> str:
        """
        自定义JSON序列化方法，返回字符串表示

        Returns:
            str: MagicRange的字符串表示，以JSON字符串形式呈现
        """
        return f'"{self.to_str()}"'

    @classmethod
    def __get_validators__(cls):
        """兼容v1版本的验证器方法，提供向后兼容"""
        yield cls.validate

    @classmethod
    def validate(cls, v):
        """兼容v1版本的验证方法"""
        if isinstance(v, cls):
            return v
        if isinstance(v, str):
            return cls.parse_range_str(v)
        return v

    @classmethod
    def model_validate(cls, obj, *args, **kwargs):
        """
        重写model_validate方法，支持直接从字符串解析

        Args:
            obj: 要验证的对象，可以是字符串或字典

        Returns:
            MagicRange: 解析后的MagicRange对象
        """
        if isinstance(obj, str):
            data = cls.parse_range_str(obj)
            return super().model_validate(data, *args, **kwargs)
        return super().model_validate(obj, *args, **kwargs)


# 简化实现，使用一个更直接的方法处理嵌套容器中的MagicRange
class MagicRangeContainer(BaseModel):
    """定制化的容器类，用于处理包含MagicRange字段的模型"""

    @classmethod
    def model_validate_json(cls, json_data, **kwargs):
        """
        增强的model_validate_json方法，支持字符串形式的MagicRange

        Args:
            json_data: JSON字符串
            **kwargs: 其他参数

        Returns:
            BaseModel: 验证后的对象
        """
        # 解析JSON字符串为字典
        if isinstance(json_data, str):
            data_dict = json.loads(json_data)

            # 获取类的字段类型
            for field_name, field in cls.model_fields.items():
                # 处理MagicRange类型的字段
                if field_name in data_dict and isinstance(data_dict[field_name], str):
                    if getattr(field, 'annotation', None) == MagicRange:
                        range_str = data_dict[field_name]

                        # 解析字符串形式的MagicRange
                        if range_str.strip().lower() == "all":
                            data_dict[field_name] = MagicRange.all_dict()
                        elif len(range_str.strip().split()) == 2:
                            try:
                                start, end = map(
                                    int, range_str.strip().split())
                                data_dict[field_name] = {
                                    "start": start, "end": end}
                            except ValueError:
                                # 如果无法解析为整数，保留原始字符串
                                pass
                        elif len(range_str.strip().split()) == 3:
                            try:
                                num_start, num_end, denom = map(
                                    float, range_str.strip().split())
                                data_dict[field_name] = {
                                    "ratio_numerator_start": num_start,
                                    "ratio_numerator_end": num_end,
                                    "ratio_denominator": denom
                                }
                            except ValueError:
                                # 如果无法解析为浮点数，保留原始字符串
                                pass

            # 重新序列化为JSON字符串
            json_data = json.dumps(data_dict)

        # 调用原始方法
        return super().model_validate_json(json_data, **kwargs)


def test_magic_range():
    # 测试基本解析功能
    print("基本解析测试:")
    print(MagicRange.model_validate("all"))
    print(MagicRange.model_validate("10 20"))
    print(MagicRange.model_validate("10 20 30"))

    # 测试设置total_num后的比例计算
    print("\n比例计算测试:")
    ratio_range = MagicRange.model_validate("0.2 0.5 1")
    ratio_range.total_num = 100  # 简单设置属性不需要验证
    print(f"范围: {ratio_range}")
    print(f"起始位置: {ratio_range.safe_start}")  # 应为 20
    print(f"结束位置: {ratio_range.safe_end}")    # 应为 50

    # 测试直接设置整数范围
    print("\n整数范围测试:")
    int_range = MagicRange(start=30, end=70)
    print(f"范围: {int_range}")
    print(f"起始位置: {int_range.safe_start}")
    print(f"结束位置: {int_range.safe_end}")

    # 测试空字符串输入
    print("\n空字符串测试:")
    empty_range = MagicRange.model_validate("")
    print(f"范围: {empty_range}")

    try:
        # 测试错误情况 - 单项但不是all
        MagicRange.model_validate("错误")
    except ValueError as e:
        print("\n预期的错误测试1:")
        print(f"捕获到预期的错误: {e}")

    try:
        # 测试错误情况 - 两项但不是整数
        MagicRange.model_validate("a b")
    except ValueError as e:
        print("\n预期的错误测试2:")
        print(f"捕获到预期的错误: {e}")

    # 测试较复杂的场景 - 同时设置整数和比例且值不一致
    print("\n混合设置测试 - 值不一致:")
    complex_range = MagicRange(
        start=10,
        end=20,
        ratio_numerator_start=0.2,
        ratio_numerator_end=0.4,
        ratio_denominator=1,
        total_num=100
    )

    try:
        # 这应该会引发错误，因为start和从比例计算的值不一致 (10 vs 20)
        print(f"复杂范围: {complex_range}")
        complex_range.safe_start
    except RuntimeError as e:
        print(f"捕获到预期的错误: {e}")

    # 测试较复杂的场景 - 同时设置整数和比例且值一致
    print("\n混合设置测试 - 值一致:")
    complex_range_consistent = MagicRange(
        start=20,
        end=40,
        ratio_numerator_start=0.2,
        ratio_numerator_end=0.4,
        ratio_denominator=1,
        total_num=100
    )

    # 这应该不会引发错误，因为start和从比例计算的值一致 (20 vs 20)
    print(f"复杂范围(一致): {complex_range_consistent}")
    print(f"起始位置: {complex_range_consistent.safe_start}")
    print(f"结束位置: {complex_range_consistent.safe_end}")

    # 测试边界条件 - 缺少total_num的比例范围
    print("\n边界条件测试 - 缺少total_num:")
    incomplete_range = MagicRange.model_validate("0.1 0.9 1")
    print(f"不完整范围: {incomplete_range}")
    try:
        print(incomplete_range.safe_start)
    except RuntimeError as e:
        print(f"捕获到预期的错误: {e}")

    # 测试边界条件 - 缺少start和end
    print("\n边界条件测试 - 缺少start和end:")
    missing_range = MagicRange()
    print(f"缺少范围信息: {missing_range}")
    try:
        print(missing_range.safe_start)
    except RuntimeError as e:
        print(f"捕获到预期的错误: {e}")

    # 测试边界值
    print("\n边界值测试:")
    # 测试0和负数
    print("0值测试:")
    zero_range = MagicRange.model_validate("0 0")
    print(f"范围: {zero_range}")
    print(f"起始位置: {zero_range.safe_start}")
    print(f"结束位置: {zero_range.safe_end}")

    print("\n负数测试:")
    try:
        negative_range = MagicRange.model_validate("-10 -5")
        print(f"范围: {negative_range}")
        print(f"起始位置: {negative_range.safe_start}")
        print(f"结束位置: {negative_range.safe_end}")
    except ValueError as e:
        print(f"捕获到预期的错误: {e}")

    # 测试浮点数作为比例的极端值
    print("\n浮点数极值测试:")
    extreme_ratio = MagicRange.model_validate("0 1 100")
    extreme_ratio.total_num = 1000
    print(f"范围: {extreme_ratio}")
    print(f"起始位置: {extreme_ratio.safe_start}")  # 应为 0
    print(f"结束位置: {extreme_ratio.safe_end}")    # 应为 10

    # 测试end < start的情况 (新增校验后应该会抛出错误)
    print("\n逆序范围测试:")
    try:
        reversed_range = MagicRange.model_validate("20 10")
        print(f"逆序范围: {reversed_range}")
        print("错误: 这里应该抛出错误但没有")
    except ValueError as e:
        print(f"捕获到预期的错误: {e}")

    # 测试分母为0的情况 (新增校验后应该会抛出错误)
    print("\n分母为0测试 - 创建时:")
    try:
        MagicRange.model_validate("1 2 0")
        print("错误: 这里应该抛出错误但没有")
    except ValueError as e:
        print(f"捕获到预期的错误: {e}")

    # 测试分母为0的情况 - 后续设置 (使用safe_update)
    print("\n分母为0测试 - 后续设置 (safe_update):")
    try:
        ratio_range = MagicRange.model_validate("0.1 0.9 1")
        ratio_range.ratio_denominator = 0  # 直接设置属性
        print("错误: 这里应该抛出错误但没有")
    except ValueError as e:
        print(f"捕获到预期的错误: {e}")

    # 测试直接设置分母为0 (不使用safe_update)
    print("\n分母为0测试 - 直接设置 (不安全):")
    ratio_range = MagicRange.model_validate("0.1 0.9 1")
    ratio_range.ratio_denominator = 0  # 直接设置不会触发验证
    print(f"设置后的对象: {ratio_range}")
    print("注意: 直接设置属性不会触发验证，这可能导致对象处于无效状态")

    # 测试比例上下限逆序的情况
    print("\n比例上下限逆序测试:")
    try:
        MagicRange.model_validate("0.9 0.1 1")
        print("错误: 这里应该抛出错误但没有")
    except ValueError as e:
        print(f"捕获到预期的错误: {e}")



def simple_examples():
    """使用简单三元组展示MagicRange的功能点和限制"""

    # 测试用例: (描述, 输入字符串, 是否应该抛出异常)
    test_cases = [
        # 有效输入
        ("整数范围", "10 20", False),
        ("0值范围", "0 0", False),
        ("比例范围", "0.1 0.2 1", False),
        ("全部范围(all)", "all", False),
        ("全部范围(空字符串)", "", False),
        ("紧贴边界值", "0.0 1.0 1", False),
        ("大数值范围", "1000000 2000000", False),

        # 无效输入
        ("单值非all", "something", True),
        ("非整数两值", "a b", True),
        ("分母为0", "0.1 0.2 0", True),
        ("起始值大于结束值", "20 10", True),
        ("比例起始大于结束", "0.9 0.1 1", True),
        ("多数值输入", "1 2 3 4", True),

        # 非负校验
        ("负数开始值", "-10 20", True),
        ("负数结束值", "10 -20", True),
        ("负数比例起始", "-0.1 0.2 1", True),
        ("负数比例结束", "0.1 -0.2 1", True),
        ("负数比例分母", "0.1 0.2 -1", True),
    ]

    errors = []
    # 运行测试
    for desc, input_str, should_raise in test_cases:
        try:
            r = MagicRange.model_validate(input_str)
            if should_raise:
                errors.append(f"{desc} {input_str} ❌ 应该失败但成功了")
        except Exception as e:
            if not should_raise:
                errors.append(f"{desc} {input_str} ❌ 意外失败: {type(e).__name__}")

    # 方法测试
    method_cases = [
        ("获取索引有total_num", "r = MagicRange.model_validate('0.1 0.2 1'); r.total_num = 100; s = r.safe_start; e = r.safe_end", False),
        ("获取索引无total_num",
         "r = MagicRange.model_validate('0.1 0.2 1'); s = r.safe_start", True),
        ("设置正确值", "r = MagicRange(start=10, end=20); r.start = 5; r.end = 15", False),
    ]

    for desc, code, should_raise in method_cases:
        try:
            exec(code, globals())
            if should_raise:
                errors.append(f"{desc} ❌ 应该失败但成功了")
        except Exception as e:
            if not should_raise:
                errors.append(f"{desc} ❌ 意外失败: {type(e).__name__}")

    # 只有有错误时才打印
    if errors:
        print("测试中发现以下错误:")
        for error in errors:
            print(f"- {error}")
    else:
        print("所有测试通过 ✓")


def test_magic_range_serialization():
    """测试MagicRange的序列化功能"""
    import json

    # 测试整数范围
    int_range = MagicRange(start=10, end=20)

    # 测试比例范围
    ratio_range = MagicRange(
        ratio_numerator_start=0.1,
        ratio_numerator_end=0.2,
        ratio_denominator=1
    )

    # 测试全部范围
    all_range = MagicRange.all()

    # 测试直接序列化
    print("\n直接序列化测试:")
    print(f"整数范围序列化: {int_range.model_dump_json()}")
    print(f"比例范围序列化: {ratio_range.model_dump_json()}")
    print(f"全部范围序列化: {all_range.model_dump_json()}")

    # 测试嵌套序列化
    class TestContainer(MagicRangeContainer):
        name: str
        range: MagicRange

    # 创建嵌套对象
    int_container = TestContainer(name="整数容器", range=int_range)
    ratio_container = TestContainer(name="比例容器", range=ratio_range)
    all_container = TestContainer(name="全部容器", range=all_range)

    # 测试嵌套序列化
    print("\n嵌套序列化测试:")
    print(f"整数容器序列化: {int_container.model_dump_json()}")
    print(f"比例容器序列化: {ratio_container.model_dump_json()}")
    print(f"全部容器序列化: {all_container.model_dump_json()}")

    # 测试反序列化
    print("\n反序列化测试:")
    # 从字符串创建
    int_from_str = MagicRange.model_validate("10 20")
    ratio_from_str = MagicRange.model_validate("0.1 0.2 1")
    all_from_str = MagicRange.model_validate("all")

    # 验证序列化后是否一致
    print(f"整数范围反序列化后再序列化: {int_from_str.model_dump_json()}")
    print(f"比例范围反序列化后再序列化: {ratio_from_str.model_dump_json()}")
    print(f"全部范围反序列化后再序列化: {all_from_str.model_dump_json()}")

    # 测试嵌套对象的反序列化
    print("\n嵌套反序列化测试:")
    # 创建嵌套对象的JSON字符串
    int_container_json = '{"name":"整数容器","range":"10 20"}'
    ratio_container_json = '{"name":"比例容器","range":"0.1 0.2 1"}'
    all_container_json = '{"name":"全部容器","range":"all"}'

    # 从JSON字符串反序列化
    int_container_from_json = TestContainer.model_validate_json(
        int_container_json)
    ratio_container_from_json = TestContainer.model_validate_json(
        ratio_container_json)
    all_container_from_json = TestContainer.model_validate_json(
        all_container_json)

    # 验证反序列化的对象
    print(f"整数容器反序列化: {int_container_from_json}")
    print(f"比例容器反序列化: {ratio_container_from_json}")
    print(f"全部容器反序列化: {all_container_from_json}")

    # 验证反序列化后的对象再次序列化
    print(f"整数容器反序列化后再序列化: {int_container_from_json.model_dump_json()}")
    print(f"比例容器反序列化后再序列化: {ratio_container_from_json.model_dump_json()}")
    print(f"全部容器反序列化后再序列化: {all_container_from_json.model_dump_json()}")


def usage_example():
    """
    展示MagicRange在实际项目中的使用例子，包括：
    1. 普通使用方式
    2. 嵌套在配置结构中
    3. 与JSON序列化和反序列化
    """
    # 导入必要的库
    import json

    print("\n==== MagicRange实际使用示例 ====")

    # 1. 定义一个数据集配置类
    class DatasetConfig(MagicRangeContainer):
        """数据集配置类，包含训练/验证/测试集的划分范围"""
        name: str
        train_range: MagicRange
        val_range: MagicRange
        test_range: MagicRange

    # 2. 创建一个配置实例 - 使用整数方式
    integer_config = DatasetConfig(
        name="整数范围配置",
        train_range=MagicRange(start=0, end=800),
        val_range=MagicRange(start=800, end=900),
        test_range=MagicRange(start=900, end=1000)
    )

    # 3. 创建另一个配置实例 - 使用比例方式
    ratio_config = DatasetConfig(
        name="比例范围配置",
        train_range=MagicRange(ratio_numerator_start=0,
                               ratio_numerator_end=0.8, ratio_denominator=1),
        val_range=MagicRange(ratio_numerator_start=0.8,
                             ratio_numerator_end=0.9, ratio_denominator=1),
        test_range=MagicRange(ratio_numerator_start=0.9,
                              ratio_numerator_end=1, ratio_denominator=1)
    )

    # 4. 将配置实例序列化为JSON
    integer_config_json = integer_config.model_dump_json()
    ratio_config_json = ratio_config.model_dump_json()

    print("整数范围配置JSON:")
    print(integer_config_json)
    print("\n比例范围配置JSON:")
    print(ratio_config_json)

    # 5. 从JSON字符串反序列化
    recovered_integer_config = DatasetConfig.model_validate_json(
        integer_config_json)
    recovered_ratio_config = DatasetConfig.model_validate_json(
        ratio_config_json)

    print("\n从JSON恢复的整数范围配置:")
    print(recovered_integer_config)
    print("\n从JSON恢复的比例范围配置:")
    print(recovered_ratio_config)

    # 6. 从字符串格式的JSON反序列化
    # 这种格式会更简洁，更易读
    string_format_json = '''{
        "name": "字符串格式配置",
        "train_range": "0 800",
        "val_range": "800 900",
        "test_range": "900 1000"
    }'''

    string_format_config = DatasetConfig.model_validate_json(
        string_format_json)
    print("\n从字符串格式JSON恢复的配置:")
    print(string_format_config)

    # 7. 实际应用场景 - 计算实际索引范围
    # 假设我们有1000个样本
    total_samples = 1000

    # 为比例配置设置总数
    ratio_config.train_range.total_num = total_samples
    ratio_config.val_range.total_num = total_samples
    ratio_config.test_range.total_num = total_samples

    # 获取实际的索引范围
    print("\n比例配置转换为实际索引:")
    print(
        f"训练集范围: {ratio_config.train_range.safe_start} - {ratio_config.train_range.safe_end}")
    print(
        f"验证集范围: {ratio_config.val_range.safe_start} - {ratio_config.val_range.safe_end}")
    print(
        f"测试集范围: {ratio_config.test_range.safe_start} - {ratio_config.test_range.safe_end}")

    # 8. 对比整数配置和比例配置的输出
    print("\n整数配置与比例配置对比:")
    print(
        f"整数-训练集: {integer_config.train_range.safe_start} - {integer_config.train_range.safe_end}")
    print(
        f"比例-训练集: {ratio_config.train_range.safe_start} - {ratio_config.train_range.safe_end}")
    print(
        f"整数-验证集: {integer_config.val_range.safe_start} - {integer_config.val_range.safe_end}")
    print(
        f"比例-验证集: {ratio_config.val_range.safe_start} - {ratio_config.val_range.safe_end}")

    # 9. 使用字符串创建 MagicRange
    print("\n从字符串创建MagicRange:")
    int_range_str = "100 200"
    ratio_range_str = "0.1 0.2 1"
    all_range_str = "all"

    int_range = MagicRange.model_validate(int_range_str)
    ratio_range = MagicRange.model_validate(ratio_range_str)
    all_range = MagicRange.model_validate(all_range_str)

    print(f"整数范围: {int_range}")
    print(f"比例范围: {ratio_range}")
    print(f"全部范围: {all_range}")

    # 10. 在更复杂的嵌套配置中使用
    class SplitConfig(MagicRangeContainer):
        """数据集切分配置"""
        ratio: MagicRange
        shuffle: bool = True

    class AdvancedConfig(MagicRangeContainer):
        """高级配置，包含多层嵌套结构"""
        name: str
        splits: Dict[str, SplitConfig]

    # 创建复杂配置
    advanced_config = AdvancedConfig.model_validate({
        "name": "高级配置",
        "splits": {
            "train": {
                "ratio": "all",
            },
            "val": {
                "ratio": "0.8 0.9 1",
            },
            "test": {
                "ratio": "0.9 1 1",
            }
        }
    })

    # 序列化为JSON
    advanced_json = advanced_config.model_dump_json()
    print("\n复杂嵌套配置JSON:")
    print(advanced_json)

    # 从JSON恢复
    recovered_advanced = AdvancedConfig.model_validate_json(advanced_json)
    print("\n恢复的复杂嵌套配置:")
    print(recovered_advanced)

    # 简化的字符串格式JSON
    simplified_json = '''{
        "name": "简化格式",
        "splits": {
            "train": {"ratio": "0 0.8 1", "shuffle": true},
            "val": {"ratio": "0.8 0.9 1", "shuffle": false},
            "test": {"ratio": "0.9 1 1", "shuffle": false}
        }
    }'''

    # 这里无法直接解析，因为嵌套在字典中的SplitConfig不会被MagicRangeContainer拦截
    # 这是一个限制，但可以通过预处理JSON来解决，或使用其他方法
    print("\n注意: 嵌套在字典中的MagicRange需要特殊处理")


if __name__ == "__main__":
    test_magic_range()
    simple_examples()
    test_magic_range_serialization()
    usage_example()
