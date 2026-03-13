# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 混合纠错流水线，支持多阶段纠错策略
"""
from typing import List, Optional, Union, Dict, Any

from loguru import logger

from pycorrector.confusion_corrector import ConfusionCorrector
from pycorrector.utils.error_utils import (
    StandardError,
    standard_to_legacy,
    merge_errors,
    offset_errors,
    errors_to_dict,
    errors_from_dict,
)
from pycorrector.utils.tokenizer import split_text_into_sentences_by_length


class HybridCorrector:
    """
    混合纠错流水线
    
    支持两段式策略：
    1. 先跑 ConfusionCorrector（强规则替换）
    2. 再跑指定模型纠错（kenlm/macbert/t5/gpt）
    
    合并时保证错误坐标以最初的 source 为基准。
    
    性能约束：同一个实例内模型只初始化一次。
    """
    
    VALID_MODELS = ['kenlm', 'macbert', 't5', 'gpt', 'convseq2seq']
    
    def __init__(
        self,
        model_type: str = 'kenlm',
        confusion_dict: Optional[Dict[str, str]] = None,
        confusion_path: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        初始化混合纠错器
        
        Args:
            model_type: 模型类型，可选 'kenlm', 'macbert', 't5', 'gpt', 'convseq2seq'
            confusion_dict: 混淆集字典 {error: correct}
            confusion_path: 混淆集文件路径
            model_kwargs: 模型初始化参数
            **kwargs: 其他参数
        """
        self.name = 'HybridCorrector'
        self.model_type = model_type.lower()
        
        if self.model_type not in self.VALID_MODELS:
            raise ValueError(f"model_type must be one of {self.VALID_MODELS}, got {model_type}")
        
        self._model = None
        self._model_kwargs = model_kwargs or {}
        self._model_initialized = False
        
        self._confusion_corrector = None
        self._confusion_dict = confusion_dict
        self._confusion_path = confusion_path
        self._confusion_initialized = False
    
    def _init_model(self):
        """延迟初始化模型，确保只初始化一次"""
        if self._model_initialized:
            return
        
        if self.model_type == 'kenlm':
            from pycorrector.corrector import Corrector
            self._model = Corrector(**self._model_kwargs)
        elif self.model_type == 'macbert':
            from pycorrector.macbert.macbert_corrector import MacBertCorrector
            self._model = MacBertCorrector(**self._model_kwargs)
        elif self.model_type == 't5':
            from pycorrector.t5.t5_corrector import T5Corrector
            self._model = T5Corrector(**self._model_kwargs)
        elif self.model_type == 'gpt':
            from pycorrector.gpt.gpt_corrector import GptCorrector
            self._model = GptCorrector(**self._model_kwargs)
        elif self.model_type == 'convseq2seq':
            from pycorrector.seq2seq.conv_seq2seq_corrector import ConvSeq2SeqCorrector
            self._model = ConvSeq2SeqCorrector(**self._model_kwargs)
        
        self._model_initialized = True
        logger.debug(f"Initialized {self.model_type} model for HybridCorrector")
    
    def _init_confusion(self):
        """延迟初始化混淆集纠错器"""
        if self._confusion_initialized:
            return
        
        if self._confusion_dict:
            self._confusion_corrector = ConfusionCorrector(self._confusion_dict)
        elif self._confusion_path:
            self._confusion_corrector = ConfusionCorrector(self._confusion_path)
        else:
            self._confusion_corrector = ConfusionCorrector({})
        
        self._confusion_initialized = True
    
    def correct(
        self,
        sentence: str,
        return_format: str = "legacy",
        max_length: int = 512,
        **kwargs
    ) -> Dict[str, Any]:
        """
        单条文本纠错
        
        Args:
            sentence: 待纠错的文本
            return_format: 返回格式，'legacy' 或 'standard'
            max_length: 长文本切分时的最大长度，超过此长度会自动切分处理
            **kwargs: 其他参数传递给模型纠错器
        
        Returns:
            dict: {'source': 'src', 'target': 'trg', 'errors': errors}
                - 当 return_format='legacy' 时，errors 为三元组列表 [(wrong, correct, position), ...]
                - 当 return_format='standard' 时，errors 为字典列表 [{'type': ..., 'start': ..., ...}, ...]
        """
        source_text = sentence
        
        if len(source_text) > max_length:
            return self._correct_long_text(source_text, max_length, return_format, **kwargs)
        
        return self._correct_single(source_text, return_format, **kwargs)
    
    def _correct_single(
        self,
        source_text: str,
        return_format: str = "legacy",
        **kwargs
    ) -> Dict[str, Any]:
        """
        单条短文本纠错（内部方法）
        
        Args:
            source_text: 待纠错的文本
            return_format: 返回格式
            **kwargs: 其他参数
        
        Returns:
            dict: 纠错结果
        """
        self._init_confusion()
        self._init_model()
        
        all_errors = []
        
        # 第一阶段：混淆集纠错
        confusion_result = self._confusion_corrector.correct(source_text, return_format="standard")
        intermediate_text = confusion_result['target']
        confusion_errors = confusion_result['errors']
        
        if confusion_errors:
            all_errors.extend(errors_from_dict(confusion_errors))
            logger.debug(f"Confusion stage found {len(confusion_errors)} errors")
        
        # 第二阶段：模型纠错
        if intermediate_text == source_text:
            model_result = self._model.correct(source_text, return_format="standard", **kwargs)
        else:
            model_result = self._model.correct(intermediate_text, return_format="standard", **kwargs)
        
        model_errors = model_result['errors']
        final_text = model_result['target']
        
        # 如果模型纠错产生了新的修改，需要调整坐标
        if model_errors and intermediate_text != source_text:
            model_error_objs = errors_from_dict(model_errors)
            model_error_objs = self._adjust_model_errors(
                model_error_objs, 
                source_text, 
                intermediate_text
            )
            all_errors.extend(model_error_objs)
        elif model_errors:
            all_errors.extend(errors_from_dict(model_errors))
        
        if model_errors:
            logger.debug(f"Model stage found {len(model_errors)} errors")
        
        # 合并错误，去重重叠区域
        merged_errors = merge_errors(all_errors, source_text)
        
        # 根据返回格式转换
        if return_format == "standard":
            errors = errors_to_dict(merged_errors)
        else:
            errors = standard_to_legacy(merged_errors)
        
        return {
            'source': source_text,
            'target': final_text,
            'errors': errors
        }
    
    def _correct_long_text(
        self,
        source_text: str,
        max_length: int,
        return_format: str = "legacy",
        **kwargs
    ) -> Dict[str, Any]:
        """
        处理长文本纠错（内部方法）
        
        将长文本切分后逐段纠错，最后合并结果。
        错误坐标会正确回填到整段原文坐标系。
        
        Args:
            source_text: 待纠错的长文本
            max_length: 每段的最大长度
            return_format: 返回格式
            **kwargs: 其他参数
        
        Returns:
            dict: 纠错结果
        """
        segments = split_text_into_sentences_by_length(source_text, max_length)
        
        all_errors = []
        corrected_parts = []
        
        for segment, offset in segments:
            result = self._correct_single(segment, return_format="standard", **kwargs)
            corrected_parts.append(result['target'])
            
            segment_errors = [StandardError.from_dict(e) for e in result['errors']]
            segment_errors = offset_errors(segment_errors, offset)
            all_errors.extend(segment_errors)
        
        merged_errors = merge_errors(all_errors, source_text)
        final_text = ''.join(corrected_parts)
        
        if return_format == "standard":
            errors = errors_to_dict(merged_errors)
        else:
            errors = standard_to_legacy(merged_errors)
        
        return {
            'source': source_text,
            'target': final_text,
            'errors': errors
        }
    
    def correct_batch(
        self,
        sentences: List[str],
        return_format: str = "legacy",
        max_length: int = 512,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        批量句子纠错
        
        Args:
            sentences: 句子文本列表
            return_format: 返回格式，'legacy' 或 'standard'
            max_length: 长文本切分时的最大长度
            **kwargs: 其他参数传递给模型纠错器
        
        Returns:
            list: [{'source': 'src', 'target': 'trg', 'errors': errors}, ...]
        """
        return [
            self.correct(s, return_format=return_format, max_length=max_length, **kwargs)
            for s in sentences
        ]
    
    def _adjust_model_errors(
        self,
        model_errors: List[StandardError],
        source_text: str,
        intermediate_text: str
    ) -> List[StandardError]:
        """
        调整模型纠错的错误坐标
        
        当混淆集纠错改变了文本后，模型纠错的坐标是基于中间文本的，
        需要将其映射回原始文本的坐标系。
        
        Args:
            model_errors: 模型纠错产生的错误列表（基于中间文本）
            source_text: 原始文本
            intermediate_text: 混淆集纠错后的中间文本
        
        Returns:
            List[StandardError]: 调整后的错误列表（基于原始文本）
        """
        if not model_errors:
            return []
        
        # 如果文本长度相同，说明只是替换操作，坐标可以直接使用
        if len(intermediate_text) == len(source_text):
            return model_errors
        
        # 否则需要建立映射关系
        # 这里使用简化的策略：假设混淆集纠错不会影响后续模型纠错的坐标
        # 因为混淆集纠错通常是替换等长内容
        # 如果有长度变化，需要更复杂的对齐算法
        
        # 对于长度变化的情况，使用 difflib 进行对齐
        import difflib
        matcher = difflib.SequenceMatcher(None, source_text, intermediate_text)
        
        adjusted_errors = []
        for error in model_errors:
            # 找到中间文本中该位置对应的原始文本位置
            orig_start = self._map_position(
                error.start, 
                matcher, 
                source_text, 
                intermediate_text,
                'forward'
            )
            orig_end = self._map_position(
                error.end, 
                matcher, 
                source_text, 
                intermediate_text,
                'forward'
            )
            
            adjusted_errors.append(StandardError(
                type=error.type,
                start=orig_start,
                end=orig_end,
                wrong=error.wrong,
                correct=error.correct
            ))
        
        return adjusted_errors
    
    def _map_position(
        self,
        pos: int,
        matcher,
        source_text: str,
        intermediate_text: str,
        direction: str = 'forward'
    ) -> int:
        """
        映射位置坐标
        
        Args:
            pos: 待映射的位置
            matcher: difflib.SequenceMatcher 实例
            source_text: 原始文本
            intermediate_text: 中间文本
            direction: 'forward' 从中间到原始，'backward' 从原始到中间
        
        Returns:
            int: 映射后的位置
        """
        if direction == 'forward':
            # 从中间文本位置映射到原始文本位置
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == 'equal':
                    if j1 <= pos < j2:
                        return i1 + (pos - j1)
                elif tag == 'replace':
                    if j1 <= pos < j2:
                        return i1
                elif tag == 'insert':
                    if pos == j1:
                        return i1
                elif tag == 'delete':
                    pass
            return pos
        else:
            # 从原始文本位置映射到中间文本位置
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == 'equal':
                    if i1 <= pos < i2:
                        return j1 + (pos - i1)
                elif tag == 'replace':
                    if i1 <= pos < i2:
                        return j1
                elif tag == 'insert':
                    pass
                elif tag == 'delete':
                    if pos == i1:
                        return j1
            return pos
