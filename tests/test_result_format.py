# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 测试标准结果格式和坐标准确性
"""

import sys
import unittest

sys.path.append('..')

from pycorrector.utils.error_utils import (
    get_errors,
    get_standard_errors,
    StandardError,
    standard_to_legacy,
    legacy_to_standard,
    merge_errors,
    offset_errors,
    build_corrected_text,
)


class TestStandardErrorFormat(unittest.TestCase):
    """测试标准错误格式"""
    
    def test_replace_single_char(self):
        """测试单字符替换"""
        origin = "我喜欢吃鸡"
        corrected = "我喜欢吃机"
        new_text, errors = get_errors(corrected, origin, return_format='standard')
        
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, 'replace')
        self.assertEqual(errors[0].start, 4)
        self.assertEqual(errors[0].end, 5)
        self.assertEqual(errors[0].wrong, '鸡')
        self.assertEqual(errors[0].correct, '机')
    
    def test_replace_multi_char(self):
        """测试多字符替换"""
        origin = "机七学习是人工智能"
        corrected = "机器学习是人工智能"
        new_text, errors = get_errors(corrected, origin, return_format='standard')
        
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, 'replace')
        self.assertEqual(errors[0].start, 0)
        self.assertEqual(errors[0].end, 2)
        self.assertEqual(errors[0].wrong, '机七')
        self.assertEqual(errors[0].correct, '机器')
    
    def test_insert_single_char(self):
        """测试单字符插入"""
        origin = "他德语说的很好"
        corrected = "他德德语说的很好"
        new_text, errors = get_errors(corrected, origin, return_format='standard')
        
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, 'insert')
        self.assertEqual(errors[0].start, 2)
        self.assertEqual(errors[0].end, 2)
        self.assertEqual(errors[0].wrong, '')
        self.assertEqual(errors[0].correct, '德')
    
    def test_insert_multi_char(self):
        """测试多字符插入"""
        origin = "我喜欢吃鸡，公鸡、母鸡"
        corrected = "我喜欢吃鸡，公鸡、母鸡白白"
        new_text, errors = get_errors(corrected, origin, return_format='standard')
        
        self.assertGreaterEqual(len(errors), 1)
        insert_errors = [e for e in errors if e.type == 'insert']
        self.assertGreaterEqual(len(insert_errors), 1)
    
    def test_delete_single_char(self):
        """测试单字符删除"""
        origin = "他德语说的很好"
        corrected = "他语说的很好"
        new_text, errors = get_errors(corrected, origin, return_format='standard')
        
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].type, 'delete')
        self.assertEqual(errors[0].start, 1)
        self.assertEqual(errors[0].end, 2)
        self.assertEqual(errors[0].wrong, '德')
        self.assertEqual(errors[0].correct, '')
    
    def test_delete_multi_char(self):
        """测试多字符删除"""
        origin = "我喜欢吃鸡，公鸡、母鸡、白切鸡"
        corrected = "我喜欢吃鸡，公鸡、母鸡、切鸡"
        new_text, errors = get_errors(corrected, origin, return_format='standard')
        
        self.assertGreaterEqual(len(errors), 1)
        delete_errors = [e for e in errors if e.type == 'delete']
        self.assertGreaterEqual(len(delete_errors), 1)
    
    def test_mixed_operations(self):
        """测试混合操作"""
        origin = "机七学习是人工智能领遇最能体现智能的一个分知"
        corrected = "机器学习是人工智能领域最能体现智能的一个分知"
        new_text, errors = get_errors(corrected, origin, return_format='standard')
        
        self.assertEqual(len(errors), 2)
        
        self.assertEqual(errors[0].type, 'replace')
        self.assertEqual(errors[0].start, 0)
        self.assertEqual(errors[0].end, 2)
        self.assertEqual(errors[0].wrong, '机七')
        self.assertEqual(errors[0].correct, '机器')
        
        self.assertEqual(errors[1].type, 'replace')
        self.assertEqual(errors[1].start, 9)
        self.assertEqual(errors[1].end, 11)
        self.assertEqual(errors[1].wrong, '领遇')
        self.assertEqual(errors[1].correct, '领域')


class TestLegacyCompatibility(unittest.TestCase):
    """测试遗留格式兼容性"""
    
    def test_standard_to_legacy(self):
        """测试标准格式转遗留格式"""
        standard_errors = [
            StandardError(type='replace', start=0, end=2, wrong='机七', correct='机器'),
            StandardError(type='insert', start=5, end=5, wrong='', correct='新'),
            StandardError(type='delete', start=10, end=11, wrong='错', correct=''),
        ]
        
        legacy = standard_to_legacy(standard_errors)
        
        self.assertEqual(len(legacy), 3)
        self.assertEqual(legacy[0], ('机七', '机器', 0))
        self.assertEqual(legacy[1], ('', '新', 5))
        self.assertEqual(legacy[2], ('错', '', 10))
    
    def test_legacy_to_standard(self):
        """测试遗留格式转标准格式"""
        legacy_errors = [
            ('机七', '机器', 0),
            ('', '新', 5),
            ('错', '', 10),
        ]
        
        standard = legacy_to_standard(legacy_errors)
        
        self.assertEqual(len(standard), 3)
        self.assertEqual(standard[0].type, 'replace')
        self.assertEqual(standard[0].start, 0)
        self.assertEqual(standard[0].end, 2)
        
        self.assertEqual(standard[1].type, 'insert')
        self.assertEqual(standard[1].start, 5)
        self.assertEqual(standard[1].end, 5)
        
        self.assertEqual(standard[2].type, 'delete')
        self.assertEqual(standard[2].start, 10)
        self.assertEqual(standard[2].end, 11)
    
    def test_same_input_different_format(self):
        """测试同一输入两种格式都合理"""
        origin = "少先队员因该为老人让坐"
        corrected = "少先队员应该为老人让座"
        
        new_text_std, errors_std = get_errors(corrected, origin, return_format='standard')
        new_text_leg, errors_leg = get_errors(corrected, origin, return_format='legacy')
        
        self.assertEqual(new_text_std, new_text_leg)
        self.assertEqual(len(errors_std), len(errors_leg))
        
        for std_err, leg_err in zip(errors_std, errors_leg):
            self.assertEqual(std_err.wrong, leg_err[0])
            self.assertEqual(std_err.correct, leg_err[1])
            self.assertEqual(std_err.start, leg_err[2])


class TestErrorUtils(unittest.TestCase):
    """测试错误工具函数"""
    
    def test_offset_errors(self):
        """测试错误坐标偏移"""
        errors = [
            StandardError(type='replace', start=0, end=2, wrong='机七', correct='机器'),
            StandardError(type='replace', start=5, end=7, wrong='领遇', correct='领域'),
        ]
        
        offset = 100
        offset_errors_list = offset_errors(errors, offset)
        
        self.assertEqual(offset_errors_list[0].start, 100)
        self.assertEqual(offset_errors_list[0].end, 102)
        self.assertEqual(offset_errors_list[1].start, 105)
        self.assertEqual(offset_errors_list[1].end, 107)
    
    def test_merge_errors_no_overlap(self):
        """测试合并无重叠的错误"""
        errors = [
            StandardError(type='replace', start=0, end=2, wrong='机七', correct='机器'),
            StandardError(type='replace', start=10, end=12, wrong='领遇', correct='领域'),
        ]
        
        merged = merge_errors(errors, "机七学习是人工智能领遇")
        
        self.assertEqual(len(merged), 2)
    
    def test_merge_errors_with_overlap(self):
        """测试合并有重叠的错误（后处理的优先）"""
        errors = [
            StandardError(type='replace', start=0, end=2, wrong='机七', correct='机器'),
            StandardError(type='replace', start=1, end=3, wrong='七学', correct='器学'),
        ]
        
        merged = merge_errors(errors, "机七学习")
        
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].start, 1)
        self.assertEqual(merged[0].end, 3)
    
    def test_build_corrected_text(self):
        """测试构建纠正后的文本"""
        origin = "机七学习是人工智能领遇"
        errors = [
            StandardError(type='replace', start=0, end=2, wrong='机七', correct='机器'),
            StandardError(type='replace', start=9, end=11, wrong='领遇', correct='领域'),
        ]
        
        corrected = build_corrected_text(origin, errors)
        
        self.assertEqual(corrected, "机器学习是人工智能领域")
    
    def test_standard_error_to_dict(self):
        """测试 StandardError 转 dict"""
        error = StandardError(type='replace', start=0, end=2, wrong='机七', correct='机器')
        d = error.to_dict()
        
        self.assertEqual(d['type'], 'replace')
        self.assertEqual(d['start'], 0)
        self.assertEqual(d['end'], 2)
        self.assertEqual(d['wrong'], '机七')
        self.assertEqual(d['correct'], '机器')
    
    def test_standard_error_from_dict(self):
        """测试从 dict 创建 StandardError"""
        d = {'type': 'replace', 'start': 0, 'end': 2, 'wrong': '机七', 'correct': '机器'}
        error = StandardError.from_dict(d)
        
        self.assertEqual(error.type, 'replace')
        self.assertEqual(error.start, 0)
        self.assertEqual(error.end, 2)
        self.assertEqual(error.wrong, '机七')
        self.assertEqual(error.correct, '机器')


class TestLongTextCoordinateMapping(unittest.TestCase):
    """测试长文本切分后的坐标回填"""
    
    def test_offset_preserves_all_fields(self):
        """测试偏移保留所有字段"""
        errors = [
            StandardError(type='insert', start=5, end=5, wrong='', correct='新'),
            StandardError(type='delete', start=10, end=11, wrong='错', correct=''),
        ]
        
        offset_errors_list = offset_errors(errors, 100)
        
        self.assertEqual(offset_errors_list[0].type, 'insert')
        self.assertEqual(offset_errors_list[0].wrong, '')
        self.assertEqual(offset_errors_list[0].correct, '新')
        
        self.assertEqual(offset_errors_list[1].type, 'delete')
        self.assertEqual(offset_errors_list[1].wrong, '错')
        self.assertEqual(offset_errors_list[1].correct, '')


if __name__ == '__main__':
    unittest.main()
