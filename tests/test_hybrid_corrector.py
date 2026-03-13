# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 测试混合纠错流水线
"""

import sys
import unittest

sys.path.append('..')

from pycorrector.hybrid_corrector import HybridCorrector, correct_long_text
from pycorrector.utils.error_utils import StandardError, standard_to_legacy
from pycorrector.utils.tokenizer import split_text_into_sentences_by_length


class TestHybridCorrectorInit(unittest.TestCase):
    """测试混合纠错器初始化"""
    
    def test_valid_model_types(self):
        """测试有效的模型类型"""
        valid_models = ['kenlm', 'macbert', 't5', 'gpt', 'convseq2seq']
        for model in valid_models:
            corrector = HybridCorrector(model_type=model)
            self.assertEqual(corrector.model_type, model)
    
    def test_invalid_model_type(self):
        """测试无效的模型类型"""
        with self.assertRaises(ValueError):
            HybridCorrector(model_type='invalid_model')
    
    def test_confusion_dict_init(self):
        """测试使用混淆集字典初始化"""
        confusion_dict = {'错字': '正确'}
        corrector = HybridCorrector(
            model_type='kenlm',
            confusion_dict=confusion_dict
        )
        self.assertIsNotNone(corrector)


class TestHybridCorrectorCorrect(unittest.TestCase):
    """测试混合纠错器纠错功能"""
    
    def setUp(self):
        """设置测试环境"""
        self.confusion_dict = {
            '因该': '应该',
            '让坐': '让座',
        }
        self.corrector = HybridCorrector(
            model_type='kenlm',
            confusion_dict=self.confusion_dict
        )
    
    def test_correct_with_confusion(self):
        """测试混淆集纠错"""
        result = self.corrector.correct('少先队员因该为老人让坐', return_format='standard')
        
        self.assertEqual(result['source'], '少先队员因该为老人让坐')
        self.assertIn('应该', result['target'])
        self.assertGreater(len(result['errors']), 0)
    
    def test_correct_legacy_format(self):
        """测试遗留格式输出"""
        result = self.corrector.correct('少先队员因该为老人让坐', return_format='legacy')
        
        self.assertIn('source', result)
        self.assertIn('target', result)
        self.assertIn('errors', result)
        
        if result['errors']:
            self.assertIsInstance(result['errors'][0], tuple)
            self.assertEqual(len(result['errors'][0]), 3)
    
    def test_correct_standard_format(self):
        """测试标准格式输出"""
        result = self.corrector.correct('少先队员因该为老人让坐', return_format='standard')
        
        self.assertIn('source', result)
        self.assertIn('target', result)
        self.assertIn('errors', result)
        
        if result['errors']:
            self.assertIsInstance(result['errors'][0], StandardError)
    
    def test_correct_batch(self):
        """测试批量纠错"""
        sentences = [
            '少先队员因该为老人让坐',
            '机七学习是人工智能领遇',
        ]
        
        results = self.corrector.correct_batch(sentences, return_format='standard')
        
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertIn('source', result)
            self.assertIn('target', result)
            self.assertIn('errors', result)


class TestLongTextCorrection(unittest.TestCase):
    """测试长文本纠错"""
    
    def test_split_text_by_length(self):
        """测试长文本切分"""
        text = "这是一段很长的文本，" * 100
        max_length = 128
        
        segments = split_text_into_sentences_by_length(text, max_length)
        
        for segment, offset in segments:
            self.assertLessEqual(len(segment), max_length)
        
        total_length = sum(len(seg) for seg, _ in segments)
        self.assertEqual(total_length, len(text))
    
    def test_coordinate_mapping_after_split(self):
        """测试切分后坐标回填"""
        text = "机七学习是人工智能领遇，" * 20
        
        segments = split_text_into_sentences_by_length(text, 128)
        
        all_errors = []
        for segment, offset in segments:
            from pycorrector.utils.error_utils import get_standard_errors
            corrected = segment.replace('机七', '机器').replace('领遇', '领域')
            errors = get_standard_errors(corrected, segment)
            
            for error in errors:
                all_errors.append(StandardError(
                    type=error.type,
                    start=error.start + offset,
                    end=error.end + offset,
                    wrong=error.wrong,
                    correct=error.correct
                ))
        
        for error in all_errors:
            self.assertGreaterEqual(error.start, 0)
            self.assertLessEqual(error.end, len(text))
            self.assertEqual(text[error.start:error.end], error.wrong)


class TestHybridCorrectorModelReuse(unittest.TestCase):
    """测试模型复用"""
    
    def test_model_initialized_once(self):
        """测试模型只初始化一次"""
        corrector = HybridCorrector(model_type='kenlm')
        
        corrector._init_model()
        model1 = corrector._model
        
        corrector._init_model()
        model2 = corrector._model
        
        self.assertIs(model1, model2)


class TestMergeLogic(unittest.TestCase):
    """测试合并逻辑"""
    
    def test_merge_confusion_and_model_errors(self):
        """测试合并混淆集和模型纠错的错误"""
        from pycorrector.utils.error_utils import merge_errors
        
        confusion_errors = [
            StandardError(type='replace', start=4, end=6, wrong='因该', correct='应该'),
        ]
        
        model_errors = [
            StandardError(type='replace', start=10, end=12, wrong='让坐', correct='让座'),
        ]
        
        all_errors = confusion_errors + model_errors
        merged = merge_errors(all_errors, "少先队员因该为老人让坐")
        
        self.assertEqual(len(merged), 2)
    
    def test_overlapping_errors(self):
        """测试重叠错误的处理"""
        from pycorrector.utils.error_utils import merge_errors
        
        errors = [
            StandardError(type='replace', start=0, end=2, wrong='机七', correct='机器'),
            StandardError(type='replace', start=1, end=3, wrong='七学', correct='器学'),
        ]
        
        merged = merge_errors(errors, "机七学习")
        
        self.assertEqual(len(merged), 1)


class TestFormatConsistency(unittest.TestCase):
    """测试格式一致性"""
    
    def test_same_result_different_format(self):
        """测试不同格式输出结果一致"""
        confusion_dict = {'因该': '应该'}
        corrector = HybridCorrector(model_type='kenlm', confusion_dict=confusion_dict)
        
        sentence = '少先队员因该为老人让坐'
        
        result_legacy = corrector.correct(sentence, return_format='legacy')
        result_standard = corrector.correct(sentence, return_format='standard')
        
        self.assertEqual(result_legacy['source'], result_standard['source'])
        self.assertEqual(result_legacy['target'], result_standard['target'])
        self.assertEqual(len(result_legacy['errors']), len(result_standard['errors']))


if __name__ == '__main__':
    unittest.main()
