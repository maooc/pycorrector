# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 测试混合纠错流水线
"""
import os
import sys
import unittest

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pycorrector import HybridCorrector


class TestHybridCorrector(unittest.TestCase):
    def setUp(self):
        # 初始化混合纠错器，使用kenlm模型
        self.hybrid_corrector = HybridCorrector(model_name='kenlm')

    def test_basic_correction(self):
        """测试基本纠错功能"""
        sentence = "他德语说的很好"
        result = self.hybrid_corrector.correct(sentence)
        print(f"Test basic correction: {result}")
        # 检查返回格式
        self.assertIn('source', result)
        self.assertIn('target', result)
        self.assertIn('errors', result)
        # 检查纠错结果
        self.assertNotEqual(result['source'], result['target'])

    def test_standard_format(self):
        """测试标准格式输出"""
        sentence = "他德语说的很好"
        result = self.hybrid_corrector.correct(sentence, return_format='standard')
        print(f"Test standard format: {result}")
        # 检查errors格式为字典
        for error in result['errors']:
            self.assertIsInstance(error, dict)
            self.assertIn('type', error)
            self.assertIn('start', error)
            self.assertIn('end', error)
            self.assertIn('wrong', error)
            self.assertIn('correct', error)

    def test_long_text_processing(self):
        """测试长文本处理"""
        # 创建一个长文本
        long_sentence = "他德语说的很好。" * 20  # 重复20次，形成长文本
        print(f"Long sentence length: {len(long_sentence)}")
        
        # 使用混合纠错器处理
        result = self.hybrid_corrector.correct(long_sentence, max_length=50, return_format='standard')
        print(f"Test long text: {result['target'][:100]}...")
        print(f"Errors count: {len(result['errors'])}")
        
        # 检查返回格式
        self.assertIn('source', result)
        self.assertIn('target', result)
        self.assertIn('errors', result)
        
        # 检查错误坐标是否合理（应该在原始文本长度范围内）
        for error in result['errors']:
            self.assertGreaterEqual(error['start'], 0)
            self.assertLess(error['end'], len(long_sentence))

    def test_batch_correction(self):
        """测试批量纠错功能"""
        sentences = [
            "他德语说的很好",
            "交通先行",
            "少先队员因该为老人让坐"
        ]
        results = self.hybrid_corrector.correct_batch(sentences, return_format='standard')
        print(f"Test batch correction: {len(results)} results")
        # 检查返回结果数量
        self.assertEqual(len(results), len(sentences))
        # 检查每个结果的格式
        for result in results:
            self.assertIn('source', result)
            self.assertIn('target', result)
            self.assertIn('errors', result)

    def test_different_models(self):
        """测试不同模型的混合纠错"""
        # 测试kenlm模型
        corrector_kenlm = HybridCorrector(model_name='kenlm')
        result_kenlm = corrector_kenlm.correct("他德语说的很好")
        print(f"Test kenlm model: {result_kenlm}")
        
        # 测试macbert模型（如果安装了相关依赖）
        try:
            corrector_macbert = HybridCorrector(model_name='macbert')
            result_macbert = corrector_macbert.correct("他德语说的很好")
            print(f"Test macbert model: {result_macbert}")
        except Exception as e:
            print(f"MacBert model test skipped: {e}")

    def test_error_coordinate_backfill(self):
        """测试错误坐标回填"""
        # 创建一个包含多个错误的长文本
        long_sentence = "他德语说的很好。交通先行。少先队员因该为老人让坐。" * 5
        result = self.hybrid_corrector.correct(long_sentence, max_length=30, return_format='standard')
        print(f"Test error coordinate backfill: {len(result['errors'])} errors")
        
        # 检查所有错误的坐标是否在合理范围内
        for error in result['errors']:
            start = error['start']
            end = error['end']
            self.assertGreaterEqual(start, 0)
            self.assertLess(end, len(long_sentence))
            # 检查错误内容是否与原始文本匹配
            if error['type'] != 'insert':
                self.assertEqual(error['wrong'], long_sentence[start:end])

    def test_confusion_and_model_errors(self):
        """测试混淆集和模型错误的合并，以及坐标映射"""
        # 创建一个包含混淆集错误和模型错误的文本
        # 混淆集错误："交通先行" -> "交通限行"
        # 模型错误："德语" -> "的语"
        sentence = "他德语说的很好。交通先行。"
        
        # 创建一个带有混淆集的混合纠错器
        confusion_dict = {"交通先行": "交通限行"}
        hybrid_corrector_with_confusion = HybridCorrector(model_name='kenlm', confusion_dict_path='')
        # 直接设置混淆集，绕过文件加载
        hybrid_corrector_with_confusion.confusion_corrector.custom_confusion = confusion_dict
        
        # 重新构建自动机
        try:
            from ahocorasick import Automaton
            automaton = Automaton()
            for idx, (err, truth) in enumerate(confusion_dict.items()):
                automaton.add_word(err, (idx, err, truth))
            automaton.make_automaton()
            hybrid_corrector_with_confusion.confusion_corrector.automaton = automaton
        except ImportError:
            print("ahocorasick not installed, skipping confusion test")
            return
        
        # 纠错
        result = hybrid_corrector_with_confusion.correct(sentence, return_format='standard')
        print(f"Test confusion and model errors: {result}")
        
        # 检查返回格式
        self.assertIn('source', result)
        self.assertIn('target', result)
        self.assertIn('errors', result)
        
        # 检查错误数量（至少有两个错误：混淆集和模型）
        self.assertGreaterEqual(len(result['errors']), 2)
        
        # 检查所有错误的坐标是否在合理范围内
        for error in result['errors']:
            start = error['start']
            end = error['end']
            self.assertGreaterEqual(start, 0)
            self.assertLess(end, len(sentence))
            # 检查错误内容是否与原始文本匹配
            if error['type'] != 'insert':
                self.assertEqual(error['wrong'], sentence[start:end])
        
        # 检查是否包含混淆集错误
        has_confusion_error = any('交通先行' in error.get('wrong', '') for error in result['errors'])
        self.assertTrue(has_confusion_error)
        
        # 检查是否包含模型错误
        has_model_error = any('德语' in error.get('wrong', '') for error in result['errors'])
        self.assertTrue(has_model_error)


if __name__ == '__main__':
    unittest.main()
