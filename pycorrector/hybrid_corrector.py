# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 混合纠错流水线，支持多模型组合
"""
import os
from typing import List, Optional, Dict, Tuple

from loguru import logger
import difflib

from pycorrector.confusion_corrector import ConfusionCorrector
from pycorrector.corrector import Corrector
from pycorrector.utils.tokenizer import split_text_into_sentences_by_length


class HybridCorrector:
    def __init__(
            self,
            model_name: str = 'kenlm',
            model_path: str = '',
            confusion_dict_path: str = '',
            **kwargs
    ):
        """
        混合纠错流水线
        :param model_name: str, 模型名称，支持 kenlm/macbert/t5/gpt
        :param model_path: str, 模型路径
        :param confusion_dict_path: str, 混淆集词典路径
        :param kwargs: 其他参数
        """
        self.name = 'hybrid_corrector'
        self.model_name = model_name
        self.model_path = model_path
        self.confusion_dict_path = confusion_dict_path
        self.confusion_corrector = ConfusionCorrector(confusion_dict_path)
        self.model_corrector = None
        self._initialize_model_corrector(**kwargs)

    def _initialize_model_corrector(self, **kwargs):
        """初始化模型纠错器"""
        if self.model_name == 'kenlm':
            self.model_corrector = Corrector(**kwargs)
        elif self.model_name == 'macbert':
            from pycorrector.macbert.macbert_corrector import MacBertCorrector
            self.model_corrector = MacBertCorrector(model_name_or_path=self.model_path or "shibing624/macbert4csc-base-chinese")
        elif self.model_name == 't5':
            from pycorrector.t5.t5_corrector import T5Corrector
            self.model_corrector = T5Corrector(model_name_or_path=self.model_path or "shibing624/mengzi-t5-base-chinese-correction")
        elif self.model_name == 'gpt':
            from pycorrector.gpt.gpt_corrector import GptCorrector
            self.model_corrector = GptCorrector(model_name_or_path=self.model_path or "shibing624/chinese-text-correction-1.5b")
        else:
            raise ValueError(f"Unsupported model name: {self.model_name}")
        logger.debug(f'Initialized hybrid corrector with model: {self.model_name}')

    def _build_position_map(self, original: str, confusion_corrected: str) -> Dict[int, int]:
        """建立混淆前后的位置映射
        
        Args:
            original: 原始文本
            confusion_corrected: 混淆集纠错后的文本
            
        Returns:
            字典，键为混淆后文本的位置，值为原始文本的位置
        """
        s = difflib.SequenceMatcher(None, original, confusion_corrected)
        position_map = {}
        orig_pos = 0
        conf_pos = 0
        
        for tag, i1, i2, j1, j2 in s.get_opcodes():
            if tag == 'equal':
                # 相同部分，直接映射
                for i in range(j1, j2):
                    position_map[i] = i1 + (i - j1)
                orig_pos = i2
                conf_pos = j2
            elif tag == 'replace' or tag == 'delete':
                # 删除或替换部分，映射到原始位置的开始
                for i in range(j1, j2):
                    position_map[i] = i1
                orig_pos = i2
                conf_pos = j2
            elif tag == 'insert':
                # 插入部分，映射到原始位置的插入点
                for i in range(j1, j2):
                    position_map[i] = i1
                # 原始位置不变，混淆位置前进
                conf_pos = j2
        
        return position_map

    def _map_error_to_original(self, error: Dict, position_map: Dict[int, int], original: str) -> Dict:
        """将模型阶段的错误映射到原始文本坐标系
        
        Args:
            error: 模型阶段的错误（基于混淆后文本）
            position_map: 混淆后到原始的位置映射
            original: 原始文本
            
        Returns:
            映射后的错误（基于原始文本）
        """
        mapped_error = error.copy()
        
        # 映射start位置
        if error['start'] in position_map:
            mapped_error['start'] = position_map[error['start']]
        else:
            # 找不到映射，使用最接近的位置
            mapped_error['start'] = len(original)
        
        # 映射end位置
        if error['end'] in position_map:
            mapped_error['end'] = position_map[error['end']]
        else:
            # 找不到映射，使用最接近的位置
            mapped_error['end'] = len(original)
        
        # 对于replace和delete类型，更新wrong字段
        if error['type'] in ['replace', 'delete']:
            # 确保start和end在有效范围内
            start = max(0, mapped_error['start'])
            end = min(len(original), mapped_error['end'])
            mapped_error['start'] = start
            mapped_error['end'] = end
            mapped_error['wrong'] = original[start:end]
        
        return mapped_error

    def correct(
            self,
            sentence: str,
            max_length: int = 128,
            return_format: str = 'legacy',
            **kwargs
    ):
        """
        混合纠错
        :param sentence: str, 待纠错的文本
        :param max_length: int, 长文本切分的最大长度
        :param return_format: str, 'legacy' or 'standard'
        :param kwargs: 其他参数
        :return: dict, {'source': 'src', 'target': 'trg', 'errors': [...]}
        """
        # 第一步：使用ConfusionCorrector进行强规则替换
        confusion_result = self.confusion_corrector.correct(sentence, return_format='standard')
        confusion_corrected = confusion_result['target']
        confusion_errors = confusion_result['errors']

        # 建立混淆前后的位置映射
        position_map = self._build_position_map(sentence, confusion_corrected)

        # 第二步：使用模型纠错器进行进一步纠错
        # 处理长文本
        if len(confusion_corrected) > max_length:
            # 切分长文本
            short_sentences = []
            offsets = []  # 相对于confusion_corrected的偏移
            current_pos = 0
            for i, (short_sent, _) in enumerate(split_text_into_sentences_by_length(confusion_corrected, max_length)):
                short_sentences.append(short_sent)
                offsets.append(current_pos)
                current_pos += len(short_sent)

            # 批量纠错
            model_results = self.model_corrector.correct_batch(short_sentences, return_format='standard', **kwargs)

            # 拼接结果并调整错误坐标
            model_corrected = ''
            model_errors = []
            for i, result in enumerate(model_results):
                model_corrected += result['target']
                # 调整错误坐标到confusion_corrected坐标系
                for error in result['errors']:
                    adjusted_error = error.copy()
                    adjusted_error['start'] += offsets[i]
                    adjusted_error['end'] += offsets[i]
                    # 再映射到原始文本坐标系
                    mapped_error = self._map_error_to_original(adjusted_error, position_map, sentence)
                    model_errors.append(mapped_error)
        else:
            # 直接纠错
            model_result = self.model_corrector.correct(confusion_corrected, return_format='standard', **kwargs)
            model_corrected = model_result['target']
            # 将模型错误映射到原始文本坐标系
            model_errors = []
            for error in model_result['errors']:
                mapped_error = self._map_error_to_original(error, position_map, sentence)
                model_errors.append(mapped_error)

        # 合并错误：混淆集错误 + 模型错误
        all_errors = confusion_errors + model_errors
        
        # 去重和排序
        # 简单去重：基于start和end位置
        seen = set()
        unique_errors = []
        for error in all_errors:
            key = (error['start'], error['end'])
            if key not in seen:
                seen.add(key)
                unique_errors.append(error)
        
        # 按start位置排序
        unique_errors = sorted(unique_errors, key=lambda x: x['start'])

        # 最终结果
        if return_format == 'standard':
            errors = unique_errors
        else:
            # 转换为legacy格式
            from pycorrector.utils.error_utils import standard_to_legacy
            errors = standard_to_legacy(unique_errors)

        return {
            'source': sentence,
            'target': model_corrected,
            'errors': errors
        }

    def correct_batch(
            self,
            sentences: List[str],
            max_length: int = 128,
            return_format: str = 'legacy',
            **kwargs
    ):
        """
        批量混合纠错
        :param sentences: list[str], 待纠错的文本列表
        :param max_length: int, 长文本切分的最大长度
        :param return_format: str, 'legacy' or 'standard'
        :param kwargs: 其他参数
        :return: list of dict, {'source': 'src', 'target': 'trg', 'errors': [...]}
        """
        return [self.correct(s, max_length=max_length, return_format=return_format, **kwargs) for s in sentences]
