# -*- coding: utf-8 -*-
"""
测试标准错误格式和 legacy 格式的兼容性和准确性

测试覆盖：
1. replace/insert/delete 的坐标准确性（包含连续多字符的情况）
2. legacy 与 standard 的兼容性（同一输入两种格式都合理）
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import unittest

from pycorrector.utils.error_utils import (
    get_errors,
    get_errors_standard,
    standard_to_legacy,
    legacy_to_standard,
    StandardError,
    ErrorType,
    apply_errors,
)


class TestStandardErrorFormat(unittest.TestCase):
    """测试标准错误格式"""

    def test_replace_single_char(self):
        """测试单字符替换"""
        source = '今天天气很好'
        target = '今日天气很好'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 1)
        err = errors[0]
        self.assertEqual(err.type, ErrorType.REPLACE.value)
        self.assertEqual(err.start, 1)
        self.assertEqual(err.end, 2)
        self.assertEqual(err.wrong, '天')
        self.assertEqual(err.correct, '日')

    def test_replace_multiple_chars(self):
        """测试连续多字符替换"""
        source = '他是一个学生'
        target = '她是位学生'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 1)
        err = errors[0]
        self.assertEqual(err.type, ErrorType.REPLACE.value)
        self.assertEqual(err.start, 0)
        self.assertEqual(err.end, 3)  # "他是一个"
        self.assertEqual(err.wrong, '他是一个')
        self.assertEqual(err.correct, '她是位')

    def test_insert_single_char(self):
        """测试单字符插入（多字）"""
        source = '他语说的很好'
        target = '他德语说的很好'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 1)
        err = errors[0]
        self.assertEqual(err.type, ErrorType.INSERT.value)
        self.assertEqual(err.start, 1)
        self.assertEqual(err.end, 1)  # start == end 表示插入
        self.assertEqual(err.wrong, '')
        self.assertEqual(err.correct, '德')

    def test_insert_multiple_chars(self):
        """测试连续多字符插入"""
        source = '这是个测试'
        target = '这是一个测试'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 1)
        err = errors[0]
        self.assertEqual(err.type, ErrorType.INSERT.value)
        self.assertEqual(err.start, 0)
        self.assertEqual(err.end, 0)
        self.assertEqual(err.wrong, '')
        self.assertEqual(err.correct, '这')

    def test_delete_single_char(self):
        """测试单字符删除（少字）"""
        source = '他德德语说的很好'
        target = '他德语说的很好'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 1)
        err = errors[0]
        self.assertEqual(err.type, ErrorType.DELETE.value)
        self.assertEqual(err.start, 1)
        self.assertEqual(err.end, 2)
        self.assertEqual(err.wrong, '德')
        self.assertEqual(err.correct, '')

    def test_delete_multiple_chars(self):
        """测试连续多字符删除"""
        source = '这是一个测试'
        target = '这是个测试'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 1)
        err = errors[0]
        self.assertEqual(err.type, ErrorType.DELETE.value)
        self.assertEqual(err.start, 1)
        self.assertEqual(err.end, 2)
        self.assertEqual(err.wrong, '一')
        self.assertEqual(err.correct, '')

    def test_mixed_errors(self):
        """测试混合错误类型"""
        source = '他德德语说的很好今天'
        target = '他德语说的很好明日'
        _, errors = get_errors_standard(target, source)

        # 应该有两个错误：删除一个"德"，替换"今天"为"明日"
        self.assertEqual(len(errors), 2)

        # 第一个错误：删除
        err1 = errors[0]
        self.assertEqual(err1.type, ErrorType.DELETE.value)
        self.assertEqual(err1.wrong, '德')

        # 第二个错误：替换
        err2 = errors[1]
        self.assertEqual(err2.type, ErrorType.REPLACE.value)
        self.assertEqual(err2.wrong, '今天')
        self.assertEqual(err2.correct, '明日')

    def test_no_errors(self):
        """测试无错误的情况"""
        source = '今天天气很好'
        target = '今天天气很好'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 0)

    def test_empty_strings(self):
        """测试空字符串"""
        source = ''
        target = ''
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 0)

    def test_apply_errors_replace(self):
        """测试应用替换错误"""
        source = '今天天气很好'
        errors = [
            StandardError(
                type=ErrorType.REPLACE.value,
                start=1,
                end=2,
                wrong='天',
                correct='日'
            )
        ]
        result = apply_errors(source, errors)
        self.assertEqual(result, '今日天气很好')

    def test_apply_errors_insert(self):
        """测试应用插入错误"""
        source = '他语说的很好'
        errors = [
            StandardError(
                type=ErrorType.INSERT.value,
                start=1,
                end=1,
                wrong='',
                correct='德'
            )
        ]
        result = apply_errors(source, errors)
        self.assertEqual(result, '他德语说的很好')

    def test_apply_errors_delete(self):
        """测试应用删除错误"""
        source = '他德德语说的很好'
        errors = [
            StandardError(
                type=ErrorType.DELETE.value,
                start=1,
                end=2,
                wrong='德',
                correct=''
            )
        ]
        result = apply_errors(source, errors)
        self.assertEqual(result, '他德语说的很好')

    def test_apply_errors_multiple(self):
        """测试应用多个错误"""
        source = '他德德语说的很好今天'
        errors = [
            StandardError(
                type=ErrorType.DELETE.value,
                start=1,
                end=2,
                wrong='德',
                correct=''
            ),
            StandardError(
                type=ErrorType.REPLACE.value,
                start=8,
                end=10,
                wrong='今天',
                correct='明日'
            )
        ]
        result = apply_errors(source, errors)
        self.assertEqual(result, '他德语说的很好明日')


class TestLegacyCompatibility(unittest.TestCase):
    """测试 legacy 格式的兼容性"""

    def test_standard_to_legacy_replace(self):
        """测试标准格式转换为 legacy 格式 - 替换"""
        errors = [
            StandardError(
                type=ErrorType.REPLACE.value,
                start=1,
                end=2,
                wrong='天',
                correct='日'
            )
        ]
        legacy = standard_to_legacy(errors)

        self.assertEqual(len(legacy), 1)
        self.assertEqual(legacy[0], ('天', '日', 1))

    def test_standard_to_legacy_insert(self):
        """测试标准格式转换为 legacy 格式 - 插入"""
        errors = [
            StandardError(
                type=ErrorType.INSERT.value,
                start=1,
                end=1,
                wrong='',
                correct='德'
            )
        ]
        legacy = standard_to_legacy(errors)

        self.assertEqual(len(legacy), 1)
        self.assertEqual(legacy[0], ('', '德', 1))

    def test_standard_to_legacy_delete(self):
        """测试标准格式转换为 legacy 格式 - 删除"""
        errors = [
            StandardError(
                type=ErrorType.DELETE.value,
                start=1,
                end=3,
                wrong='德语',
                correct=''
            )
        ]
        legacy = standard_to_legacy(errors)

        self.assertEqual(len(legacy), 2)
        self.assertEqual(legacy[0], ('德', '', 1))
        self.assertEqual(legacy[1], ('语', '', 2))

    def test_legacy_to_standard_replace(self):
        """测试 legacy 格式转换为标准格式 - 替换"""
        legacy = [('天', '日', 1)]
        source = '今天天气很好'
        errors = legacy_to_standard(legacy, source)

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, ErrorType.REPLACE.value)
        self.assertEqual(errors[0].wrong, '天')
        self.assertEqual(errors[0].correct, '日')

    def test_legacy_to_standard_insert(self):
        """测试 legacy 格式转换为标准格式 - 插入"""
        legacy = [('', '德', 1)]
        source = '他语说的很好'
        errors = legacy_to_standard(legacy, source)

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, ErrorType.INSERT.value)
        self.assertEqual(errors[0].correct, '德')

    def test_legacy_to_standard_delete(self):
        """测试 legacy 格式转换为标准格式 - 删除"""
        legacy = [('德', '', 1), ('德', '', 2)]
        source = '他德德语说的很好'
        errors = legacy_to_standard(legacy, source)

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, ErrorType.DELETE.value)
        self.assertEqual(errors[0].wrong, '德德')

    def test_roundtrip_conversion(self):
        """测试往返转换"""
        # 从 standard 到 legacy 再到 standard
        original = [
            StandardError(
                type=ErrorType.REPLACE.value,
                start=1,
                end=2,
                wrong='天',
                correct='日'
            )
        ]
        legacy = standard_to_legacy(original)
        result = legacy_to_standard(legacy, '今天天气很好')

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].type, original[0].type)
        self.assertEqual(result[0].wrong, original[0].wrong)
        self.assertEqual(result[0].correct, original[0].correct)

    def test_get_errors_legacy_format(self):
        """测试 get_errors 函数返回 legacy 格式"""
        source = '今天天气很好'
        target = '今日天气很好'
        _, errors = get_errors(target, source, return_format='legacy')

        self.assertIsInstance(errors, list)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0], ('天', '日', 1))

    def test_get_errors_standard_format(self):
        """测试 get_errors 函数返回 standard 格式"""
        source = '今天天气很好'
        target = '今日天气很好'
        _, errors = get_errors(target, source, return_format='standard')

        self.assertIsInstance(errors, list)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], dict)
        self.assertEqual(errors[0]['type'], 'replace')
        self.assertEqual(errors[0]['wrong'], '天')
        self.assertEqual(errors[0]['correct'], '日')


class TestContinuousErrors(unittest.TestCase):
    """测试连续多字符错误"""

    def test_continuous_replace(self):
        """测试连续替换"""
        source = '一二三四五'
        target = '壹贰叁四五'
        _, errors = get_errors_standard(target, source)

        # 应该合并为一个替换错误
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].wrong, '一二三')
        self.assertEqual(errors[0].correct, '壹贰叁')

    def test_continuous_delete(self):
        """测试连续删除"""
        source = '一二三四五'
        target = '一四五'
        _, errors = get_errors_standard(target, source)

        # 应该合并为一个删除错误
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, ErrorType.DELETE.value)
        self.assertEqual(errors[0].wrong, '二三')

    def test_continuous_insert(self):
        """测试连续插入"""
        source = '一四五'
        target = '一二三四五'
        _, errors = get_errors_standard(target, source)

        # 应该合并为一个插入错误
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, ErrorType.INSERT.value)
        self.assertEqual(errors[0].correct, '二三')


class TestEdgeCases(unittest.TestCase):
    """测试边界情况"""

    def test_unicode_characters(self):
        """测试 Unicode 字符"""
        source = 'Hello世界'
        target = 'Hi世界'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].wrong, 'Hello')
        self.assertEqual(errors[0].correct, 'Hi')

    def test_punctuation(self):
        """测试标点符号"""
        source = '他说：你好。'
        target = '他说，你好！'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 2)

    def test_position_boundary(self):
        """测试位置边界"""
        source = '开始结束'
        target = '开始和结束'
        _, errors = get_errors_standard(target, source)

        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].start, 2)
        self.assertEqual(errors[0].end, 2)  # 插入位置


if __name__ == '__main__':
    unittest.main()
