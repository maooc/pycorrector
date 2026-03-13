# -*- coding: utf-8 -*-
"""
测试混合纠错流水线 HybridCorrector

测试覆盖：
1. 混合流水线的合并逻辑
2. 长文本切分后的坐标回填
3. 两段式策略（混淆集 + 模型）
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import unittest
from unittest.mock import Mock, MagicMock

from pycorrector.hybrid_corrector import HybridCorrector
from pycorrector.confusion_corrector import ConfusionCorrector
from pycorrector.utils.error_utils import StandardError, ErrorType


class TestHybridCorrectorBasic(unittest.TestCase):
    """测试 HybridCorrector 基本功能"""

    def test_init_with_confusion_dict(self):
        """测试使用字典初始化混淆集"""
        confusion_dict = {'因该': '应该', '让坐': '让座'}
        corrector = HybridCorrector(
            custom_confusion_path_or_dict=confusion_dict,
            model_name='kenlm',
            lazy_load=True
        )

        self.assertIsNotNone(corrector.confusion_corrector)
        self.assertEqual(corrector.model_name, 'kenlm')

    def test_init_with_confusion_corrector(self):
        """测试使用 ConfusionCorrector 实例初始化"""
        confusion_dict = {'因该': '应该'}
        confusion_corrector = ConfusionCorrector(confusion_dict)

        corrector = HybridCorrector(
            confusion_corrector=confusion_corrector,
            model_name='kenlm',
            lazy_load=True
        )

        self.assertEqual(corrector.confusion_corrector, confusion_corrector)

    def test_init_without_confusion(self):
        """测试不配置混淆集"""
        corrector = HybridCorrector(
            model_name='kenlm',
            lazy_load=True
        )

        self.assertIsNone(corrector.confusion_corrector)

    def test_init_without_model(self):
        """测试不配置模型"""
        confusion_dict = {'因该': '应该'}
        corrector = HybridCorrector(
            custom_confusion_path_or_dict=confusion_dict,
            lazy_load=True
        )

        self.assertIsNone(corrector.model_corrector)


class TestHybridCorrectorLogic(unittest.TestCase):
    """测试混合纠错逻辑"""

    def setUp(self):
        """设置测试环境"""
        self.confusion_dict = {
            '因该': '应该',
            '让坐': '让座',
        }

    def test_confusion_only_correction(self):
        """测试仅使用混淆集纠错"""
        corrector = HybridCorrector(
            custom_confusion_path_or_dict=self.confusion_dict,
            lazy_load=True
        )

        result = corrector.correct('少先队员因该为老人让坐', return_format='standard')

        self.assertEqual(result['source'], '少先队员因该为老人让坐')
        self.assertEqual(result['target'], '少先队员应该为老人让座')

        # 检查错误
        errors = result['errors']
        self.assertEqual(len(errors), 2)

        # 验证错误类型和位置
        error_types = [e['type'] for e in errors]
        self.assertIn('replace', error_types)

    def test_legacy_format_output(self):
        """测试 legacy 格式输出"""
        corrector = HybridCorrector(
            custom_confusion_path_or_dict=self.confusion_dict,
            lazy_load=True
        )

        result = corrector.correct('少先队员因该为老人让坐', return_format='legacy')

        self.assertIn('errors', result)
        errors = result['errors']
        self.assertIsInstance(errors, list)
        if errors:  # 如果有错误，检查格式
            self.assertIsInstance(errors[0], tuple)
            self.assertEqual(len(errors[0]), 3)  # (wrong, correct, position)

    def test_standard_format_output(self):
        """测试 standard 格式输出"""
        corrector = HybridCorrector(
            custom_confusion_path_or_dict=self.confusion_dict,
            lazy_load=True
        )

        result = corrector.correct('少先队员因该为老人让坐', return_format='standard')

        self.assertIn('errors', result)
        errors = result['errors']
        self.assertIsInstance(errors, list)
        if errors:  # 如果有错误，检查格式
            self.assertIsInstance(errors[0], dict)
            self.assertIn('type', errors[0])
            self.assertIn('start', errors[0])
            self.assertIn('end', errors[0])
            self.assertIn('wrong', errors[0])
            self.assertIn('correct', errors[0])


class TestHybridCorrectorBatch(unittest.TestCase):
    """测试批量纠错"""

    def setUp(self):
        """设置测试环境"""
        self.confusion_dict = {'因该': '应该'}
        self.corrector = HybridCorrector(
            custom_confusion_path_or_dict=self.confusion_dict,
            model_name='kenlm',
            lazy_load=True
        )

    def test_batch_correction(self):
        """测试批量纠错"""
        sentences = [
            '少先队员因该为老人让座',
            '今天天气很好',
        ]

        results = self.corrector.correct_batch(sentences, return_format='standard')

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]['source'], sentences[0])
        self.assertEqual(results[1]['source'], sentences[1])

    def test_batch_legacy_format(self):
        """测试批量 legacy 格式"""
        sentences = ['少先队员因该为老人让座']

        results = self.corrector.correct_batch(sentences, return_format='legacy')

        self.assertEqual(len(results), 1)
        self.assertIn('errors', results[0])


class TestLongTextProcessing(unittest.TestCase):
    """测试长文本处理"""

    def setUp(self):
        """设置测试环境"""
        self.confusion_dict = {'因该': '应该'}
        self.corrector = HybridCorrector(
            custom_confusion_path_or_dict=self.confusion_dict,
            model_name='kenlm',
            lazy_load=True
        )

    def test_long_text_splitting(self):
        """测试长文本切分"""
        # 构造一个超过 max_length 的长文本
        long_text = '今天天气很好。' * 50  # 约 350 字符

        result = self.corrector.correct(long_text, return_format='standard')

        self.assertEqual(result['source'], long_text)
        self.assertIn('target', result)
        self.assertIn('errors', result)

    def test_long_text_batch(self):
        """测试批量长文本"""
        long_text = '今天天气很好。' * 50
        sentences = [long_text, '短句']

        results = self.corrector.correct_batch(sentences, max_length=128)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]['source'], long_text)
        self.assertEqual(results[1]['source'], '短句')


class TestErrorPositionAdjustment(unittest.TestCase):
    """测试错误位置调整"""

    def test_adjust_error_positions(self):
        """测试错误位置调整函数"""
        from pycorrector.utils.error_utils import adjust_error_positions

        errors = [
            StandardError(
                type=ErrorType.REPLACE.value,
                start=1,
                end=2,
                wrong='天',
                correct='日'
            ),
            StandardError(
                type=ErrorType.INSERT.value,
                start=5,
                end=5,
                wrong='',
                correct='啊'
            )
        ]

        adjusted = adjust_error_positions(errors, 10)

        self.assertEqual(adjusted[0].start, 11)
        self.assertEqual(adjusted[0].end, 12)
        self.assertEqual(adjusted[1].start, 15)
        self.assertEqual(adjusted[1].end, 15)


class TestErrorMerging(unittest.TestCase):
    """测试错误合并"""

    def test_merge_non_overlapping_errors(self):
        """测试合并非重叠错误"""
        from pycorrector.utils.error_utils import merge_errors

        errors_list = [
            [
                StandardError(
                    type=ErrorType.REPLACE.value,
                    start=1,
                    end=2,
                    wrong='天',
                    correct='日'
                )
            ],
            [
                StandardError(
                    type=ErrorType.REPLACE.value,
                    start=5,
                    end=6,
                    wrong='好',
                    correct='棒'
                )
            ]
        ]

        merged = merge_errors('今天天气很好', errors_list)

        self.assertEqual(len(merged), 2)

    def test_merge_overlapping_errors(self):
        """测试合并重叠错误"""
        from pycorrector.utils.error_utils import merge_errors

        errors_list = [
            [
                StandardError(
                    type=ErrorType.REPLACE.value,
                    start=1,
                    end=4,
                    wrong='天天气',
                    correct='日天气'
                )
            ],
            [
                StandardError(
                    type=ErrorType.REPLACE.value,
                    start=2,
                    end=3,
                    wrong='气',
                    correct='汽'
                )
            ]
        ]

        merged = merge_errors('今天天气很好', errors_list)

        # 重叠时应该保留第一个
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].wrong, '天天气')


class TestModelLazyLoading(unittest.TestCase):
    """测试模型延迟加载"""

    def test_lazy_loading(self):
        """测试模型延迟加载"""
        corrector = HybridCorrector(
            custom_confusion_path_or_dict={'因该': '应该'},
            model_name='kenlm',
            lazy_load=True
        )

        # 初始化时模型应该未加载
        self.assertFalse(corrector._model_initialized)
        self.assertIsNone(corrector._model_corrector)

    def test_eager_loading(self):
        """测试立即加载"""
        corrector = HybridCorrector(
            custom_confusion_path_or_dict={'因该': '应该'},
            model_name='kenlm',
            lazy_load=False
        )

        # 初始化时模型应该已加载
        self.assertTrue(corrector._model_initialized)
        self.assertIsNotNone(corrector._model_corrector)


class TestUnsupportedModel(unittest.TestCase):
    """测试不支持的模型"""

    def test_unsupported_model_name(self):
        """测试不支持的模型名称"""
        corrector = HybridCorrector(
            model_name='unsupported_model',
            lazy_load=True
        )

        with self.assertRaises(ValueError) as context:
            corrector._init_model_corrector()

        self.assertIn('Unsupported model name', str(context.exception))


if __name__ == '__main__':
    unittest.main()
