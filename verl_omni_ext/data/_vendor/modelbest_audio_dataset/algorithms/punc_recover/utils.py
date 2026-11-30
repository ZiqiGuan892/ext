from __future__ import annotations
import string
import unittest

# 获取所有中英文标点符号
chinese_punc = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｢｣､、〃《》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—''‛""„‟…‧﹏."
english_punc = string.punctuation

all_punc = chinese_punc + english_punc


def is_contains_punc(text: str) -> bool:
    """
    检查文本中是否包含标点符号
    对于 I‘m I'm 这种文本，认为没有标点符号
    对于 text-text 这种文本，认为没有标点符号
    # 定义单词内部可能出现的标点符号
    # 英文中常见的单词内部标点：
    # 1. 撇号(')：用于缩写和所有格，如 I'm, don't, John's
    # 2. 连字符(-)：用于连接复合词，如 text-based, up-to-date
    # 3. 点(.)：用于缩写，如 Ph.D., Mr., Dr.
    # 4. 斜杠(/)：用于某些组合词，如 and/or, 9/11
    # 5. 人名中的连接符号，如 海伦·凯勒


    Args:
        text: 输入的文本字符串

    Returns:
        bool: 如果包含标点符号返回True，否则返回False
    """
    inword_puncs = "'‘-/·"
    return any(char in text for char in all_punc if char not in inword_puncs)


class TestPunctuationDetection(unittest.TestCase):
    """
    测试标点符号检测函数的单元测试类
    """

    def test_is_contains_punc(self):
        """测试is_contains_punc函数"""
        self.assertTrue(is_contains_punc("你好，世界！"))
        self.assertTrue(is_contains_punc("这是一个测试。"))
        self.assertTrue(is_contains_punc("「引用」内容《书名》"))
        self.assertFalse(is_contains_punc("你好世界"))
        self.assertTrue(is_contains_punc("Let's not go there. Let's see if there are any planes on the water. This place may belong to the local people. That's what I think. Because It's really comfortable here. If you just walk around. All right. Let's not go there. Turn around. Let's take a look at the lake."))

    def test_chinese_punctuation(self):
        """测试中文标点符号检测"""
        # 包含中文标点的样本
        self.assertTrue(is_contains_punc("你好，世界！"))
        self.assertTrue(is_contains_punc("这是一个测试。"))
        self.assertTrue(is_contains_punc("「引用」内容《书名》"))

        # 不包含标点的样本
        self.assertFalse(is_contains_punc("你好世界"))

    def test_english_punctuation(self):
        """测试英文标点符号检测"""
        # 包含英文标点的样本
        self.assertTrue(is_contains_punc("Hello, world!"))
        self.assertTrue(is_contains_punc("This is a test."))
        self.assertTrue(is_contains_punc("He said: \"I'm fine.\""))

        # 不包含标点的样本
        self.assertFalse(is_contains_punc("Hello world"))

    def test_mixed_punctuation(self):
        """测试中英文混合文本的标点符号检测"""
        # 中英文混合，包含标点
        self.assertTrue(is_contains_punc("Hello，世界！"))
        self.assertTrue(is_contains_punc("你好, world!"))

        # 中英文混合，不包含标点
        self.assertFalse(is_contains_punc("你好world"))


if __name__ == "__main__":
    unittest.main()
