# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 测试标准纠错结果格式
"""
import os
import sys
import unittest

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pycorrector import Corrector, ConfusionCorrector
from pycorrector.utils.error_utils import get_errors, standard_to_legacy


class TestResultFormat(unittest.TestCase):
    def setUp(self):
        self.corrector = Corrector()
        self.confusion_corrector = ConfusionCorrector()

    def test_standard_format_replace(self):
        """测试replace类型的标准格式"""
        sentence = "他德语说的很好"
        result = self.corrector.correct(sentence, return_format='standard')
        print(f"Test replace: {result}")
        # 检查返回格式
        self.assertIn('source', result)
        self.assertIn('target', result)
        self.assertIn('errors', result)
        # 检查errors格式
        for error in result['errors']:
            self.assertIn('type', error)
            self.assertIn('start', error)
            self.assertIn('end', error)
            self.assertIn('wrong', error)
            self.assertIn('correct', error)
            self.assertEqual(error['type'], 'replace')

    def test_standard_format_insert_delete(self):
        """测试insert和delete类型的标准格式"""
        # 测试insert
        sentence1 = "内容提要在知识产权学科领域里"
        corrected1 = "内容提要——在知识产权学科领域里"
        _, errors1 = get_errors(corrected1, sentence1, return_format='standard')
        print(f"Test insert: {errors1}")
        for error in errors1:
            self.assertEqual(error['type'], 'insert')
            self.assertEqual(error['start'], error['end'])
            self.assertEqual(error['wrong'], '')
            self.assertNotEqual(error['correct'], '')

        # 测试delete
        sentence2 = "他德语说的很好"
        corrected2 = "他语说的很好"
        _, errors2 = get_errors(corrected2, sentence2, return_format='standard')
        print(f"Test delete: {errors2}")
        for error in errors2:
            self.assertEqual(error['type'], 'delete')
            self.assertNotEqual(error['start'], error['end'])
            self.assertNotEqual(error['wrong'], '')
            self.assertEqual(error['correct'], '')

    def test_continuous_errors(self):
        """测试连续多字符错误的处理"""
        sentence = "三步检验法（三-steptest）：若要"
        corrected = "三步检验法（three-step test）：若要"
        _, errors = get_errors(corrected, sentence, return_format='standard')
        print(f"Test continuous errors: {errors}")
        # 应该将连续的错误合并为一个错误
        self.assertEqual(len(errors), 1)
        error = errors[0]
        self.assertEqual(error['type'], 'replace')
        self.assertEqual(error['wrong'], '三-steptest')
        self.assertEqual(error['correct'], 'three-step test')

    def test_legacy_compatibility(self):
        """测试legacy格式的兼容性"""
        sentence = "他德语说的很好"
        # 测试legacy格式
        result_legacy = self.corrector.correct(sentence, return_format='legacy')
        print(f"Test legacy format: {result_legacy}")
        # 检查errors格式为三元组
        for error in result_legacy['errors']:
            self.assertEqual(len(error), 3)

        # 测试standard格式
        result_standard = self.corrector.correct(sentence, return_format='standard')
        print(f"Test standard format: {result_standard}")
        # 检查errors格式为字典
        for error in result_standard['errors']:
            self.assertIsInstance(error, dict)

    def test_standard_to_legacy_conversion(self):
        """测试标准格式到legacy格式的转换"""
        standard_errors = [
            {
                'type': 'replace',
                'start': 1,
                'end': 3,
                'wrong': '德语',
                'correct': '的语'
            },
            {
                'type': 'insert',
                'start': 0,
                'end': 0,
                'wrong': '',
                'correct': '你'
            },
            {
                'type': 'delete',
                'start': 4,
                'end': 5,
                'wrong': '说',
                'correct': ''
            }
        ]
        legacy_errors = standard_to_legacy(standard_errors)
        print(f"Test conversion: {legacy_errors}")
        # 检查转换结果
        self.assertEqual(len(legacy_errors), 4)  # 2个replace + 1个insert + 1个delete

    def test_confusion_corrector_format(self):
        """测试ConfusionCorrector的格式支持"""
        sentence = "交通先行"
        # 测试legacy格式
        result_legacy = self.confusion_corrector.correct(sentence, return_format='legacy')
        print(f"Test confusion legacy: {result_legacy}")
        # 测试standard格式
        result_standard = self.confusion_corrector.correct(sentence, return_format='standard')
        print(f"Test confusion standard: {result_standard}")
        # 检查两种格式都能正确返回
        self.assertIn('errors', result_legacy)
        self.assertIn('errors', result_standard)


if __name__ == '__main__':
    unittest.main()
