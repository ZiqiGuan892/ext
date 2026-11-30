"""ks3 stub — 本地文件不需要 KS3 云存储，空实现让 import 通过。

SDK 内部 ks3_tool.py 在模块顶层 from ks3.connection import Connection，
但我们读的是本地 SSTable 文件，不需要 KS3。这个 stub 模块放在 _vendor/
同级，让 Python 能找到 ks3 包但不实际执行任何操作。
"""
import sys
import types


def _make_ks3_stub():
    """创建 ks3 模块的 stub，所有类/函数都是空实现。"""
    ks3 = types.ModuleType("ks3")
    ks3.__path__ = []  # 标记为 package

    connection = types.ModuleType("ks3.connection")
    key_mod = types.ModuleType("ks3.key")
    errors = types.ModuleType("ks3.errors")

    class _Stub:
        def __init__(self, *args, **kwargs):
            pass
        def __getattr__(self, name):
            return _Stub

    connection.Connection = _Stub
    key_mod.Key = _Stub
    errors.Ks3ClientError = Exception
    errors.Ks3ServiceError = Exception

    ks3.connection = connection
    ks3.key = key_mod
    ks3.errors = errors

    sys.modules["ks3"] = ks3
    sys.modules["ks3.connection"] = connection
    sys.modules["ks3.key"] = key_mod
    sys.modules["ks3.errors"] = errors


_make_ks3_stub()
