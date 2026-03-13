# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 混合纠错流水线，支持多阶段纠错策略
"""
from typing import List, Dict, Any, Optional, Union
from loguru import logger

from pycorrector.confusion_corrector import ConfusionCorrector
from pycorrector.corrector import Corrector
from pycorrector.utils.error_utils import (
    StandardError, get_errors_standard, adjust_error_positions,
    merge_errors, apply_errors, legacy_to_standard
)


class HybridCorrector:
    """
    混合纠错流水线

    支持两段式策略：
    1. 第一阶段：ConfusionCorrector（强规则替换）
    2. 第二阶段：模型纠错（kenlm 的 Corrector 或 macbert/t5/gpt 等）

    合并结果时保证错误坐标以最初 source 为基准。
    """

    def __init__(
            self,
            confusion_corrector: Optional[ConfusionCorrector] = None,
            model_corrector: Optional[Any] = None,
            custom_confusion_path_or_dict: Union[str, Dict[str, str]] = '',
            model_name: str = 'kenlm',
            model_kwargs: Optional[Dict[str, Any]] = None,
            lazy_load: bool = True
    ):
        """
        初始化混合纠错器

        :param confusion_corrector: 自定义 ConfusionCorrector 实例
        :param model_corrector: 自定义模型纠错器实例
        :param custom_confusion_path_or_dict: 混淆集路径或字典（当 confusion_corrector 为 None 时使用）
        :param model_name: 模型名称，可选 'kenlm', 'macbert', 't5', 'gpt', 'convseq2seq'
        :param model_kwargs: 模型初始化参数
        :param lazy_load: 是否延迟加载模型（默认 True，首次调用时加载）
        """
        self.name = 'HybridCorrector'
        self.model_name = model_name
        self.model_kwargs = model_kwargs or {}
        self.lazy_load = lazy_load

        # 初始化混淆集纠错器
        if confusion_corrector is not None:
            self.confusion_corrector = confusion_corrector
        elif custom_confusion_path_or_dict:
            self.confusion_corrector = ConfusionCorrector(custom_confusion_path_or_dict)
        else:
            self.confusion_corrector = None

        # 模型纠错器（可能延迟加载）
        self._model_corrector = model_corrector
        self._model_initialized = model_corrector is not None

    def _init_model_corrector(self):
        """初始化模型纠错器"""
        if self._model_initialized:
            return

        logger.debug(f"Initializing model corrector: {self.model_name}")

        if self.model_name == 'kenlm':
            self._model_corrector = Corrector(**self.model_kwargs)
        elif self.model_name == 'macbert':
            from pycorrector.macbert.macbert_corrector import MacBertCorrector
            model_path = self.model_kwargs.get('model_name_or_path', 'shibing624/macbert4csc-base-chinese')
            self._model_corrector = MacBertCorrector(model_name_or_path=model_path)
        elif self.model_name == 't5':
            from pycorrector.t5.t5_corrector import T5Corrector
            model_path = self.model_kwargs.get('model_name_or_path', 'shibing624/mengzi-t5-base-chinese-correction')
            self._model_corrector = T5Corrector(model_name_or_path=model_path)
        elif self.model_name == 'gpt':
            from pycorrector.gpt.gpt_corrector import GptCorrector
            model_path = self.model_kwargs.get('model_name_or_path', 'shibing624/chinese-text-correction-1.5b')
            self._model_corrector = GptCorrector(model_name_or_path=model_path)
        elif self.model_name == 'convseq2seq':
            from pycorrector.seq2seq.conv_seq2seq_corrector import ConvSeq2SeqCorrector
            self._model_corrector = ConvSeq2SeqCorrector(**self.model_kwargs)
        else:
            raise ValueError(f"Unsupported model name: {self.model_name}")

        self._model_initialized = True
        logger.debug(f"Model corrector initialized: {self.model_name}")

    @property
    def model_corrector(self):
        """获取模型纠错器（支持延迟加载）"""
        if not self._model_initialized and self.lazy_load:
            self._init_model_corrector()
        return self._model_corrector

    def _correct_with_confusion(self, sentence: str) -> tuple:
        """
        使用混淆集纠错

        :param sentence: 输入句子
        :return: (corrected_text, errors)
        """
        if self.confusion_corrector is None:
            return sentence, []

        result = self.confusion_corrector.correct(sentence)
        return result['target'], result['errors']

    def _correct_with_model(self, sentence: str, return_format: str = 'legacy') -> tuple:
        """
        使用模型纠错

        :param sentence: 输入句子
        :param return_format: 返回格式
        :return: (corrected_text, errors)
        """
        if self.model_corrector is None:
            return sentence, []

        result = self.model_corrector.correct(sentence, return_format=return_format)
        return result['target'], result['errors']

    def correct(self, sentence: str, return_format: str = 'legacy') -> Dict[str, Any]:
        """
        单条文本纠错（两段式策略）

        流程：
        1. 先使用 ConfusionCorrector 进行强规则替换
        2. 再使用模型纠错器进行纠错
        3. 合并结果，错误坐标以最初 source 为基准

        :param sentence: 输入句子
        :param return_format: 返回格式，'legacy' 或 'standard'
        :return: {'source': 'src', 'target': 'trg', 'errors': [...]}
        """
        original_source = sentence
        all_standard_errors = []

        # 第一阶段：混淆集纠错
        if self.confusion_corrector is not None:
            confusion_target, confusion_errors = self._correct_with_confusion(sentence)
            # 转换为标准格式
            if confusion_errors:
                if isinstance(confusion_errors[0], dict):
                    # 已经是 standard 格式
                    confusion_standard = [StandardError.from_dict(e) for e in confusion_errors]
                else:
                    # legacy 格式，需要转换
                    confusion_standard = legacy_to_standard(confusion_errors, sentence)
                all_standard_errors.extend(confusion_standard)
            sentence = confusion_target

        # 第二阶段：模型纠错
        if self.model_corrector is not None:
            # 使用 standard 格式获取错误，以便正确处理坐标
            model_target, model_errors = self._correct_with_model(sentence, return_format='standard')
            if model_errors:
                model_standard = [StandardError.from_dict(e) for e in model_errors]
                # 调整坐标：模型纠错的 source 是混淆集纠错后的结果
                # 需要将坐标映射回原始 source
                if self.confusion_corrector is not None:
                    model_standard = self._adjust_model_errors_to_original(
                        model_standard, original_source, sentence
                    )
                all_standard_errors.extend(model_standard)
            final_target = model_target
        else:
            final_target = sentence

        # 合并错误（处理重叠）
        merged_errors = merge_errors(original_source, [all_standard_errors])

        # 根据 return_format 返回结果
        if return_format == 'standard':
            errors = [e.to_dict() for e in merged_errors]
        else:
            # 转换为 legacy 格式
            from pycorrector.utils.error_utils import standard_to_legacy
            errors = standard_to_legacy(merged_errors)

        return {
            'source': original_source,
            'target': final_target,
            'errors': errors
        }

    def _adjust_model_errors_to_original(
            self,
            model_errors: List[StandardError],
            original_source: str,
            confusion_corrected: str
    ) -> List[StandardError]:
        """
        将模型纠错的坐标调整回原始 source 的坐标系

        由于模型纠错是在混淆集纠错后的文本上进行的，
        需要将错误位置映射回原始文本的坐标。

        :param model_errors: 模型纠错的错误列表
        :param original_source: 原始文本
        :param confusion_corrected: 混淆集纠错后的文本
        :return: 调整后的错误列表
        """
        if not model_errors:
            return []

        # 计算混淆集纠错前后的位置映射
        # 使用 difflib 计算位置映射关系
        import difflib
        s = difflib.SequenceMatcher(None, original_source, confusion_corrected)

        # 构建位置映射表：confusion_corrected 的位置 -> original_source 的位置
        pos_map = {}
        for tag, i1, i2, j1, j2 in s.get_opcodes():
            if tag == 'equal':
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    pos_map[j] = i
            elif tag == 'replace':
                # 替换：将 confusion_corrected 的 j 位置映射到 original_source 的 i1 位置
                for j in range(j1, j2):
                    pos_map[j] = i1
            elif tag == 'delete':
                # 删除：original_source 中有，confusion_corrected 中没有
                pass
            elif tag == 'insert':
                # 插入：confusion_corrected 中有，original_source 中没有
                # 映射到插入位置
                for j in range(j1, j2):
                    pos_map[j] = i1

        # 调整模型错误的坐标
        adjusted_errors = []
        for err in model_errors:
            # 映射 start 和 end
            new_start = pos_map.get(err.start, err.start)
            new_end = pos_map.get(err.end - 1, err.end - 1) + 1 if err.end > err.start else new_start

            adjusted_errors.append(StandardError(
                type=err.type,
                start=new_start,
                end=new_end,
                wrong=err.wrong,
                correct=err.correct
            ))

        return adjusted_errors

    def correct_batch(
            self,
            sentences: List[str],
            return_format: str = 'legacy',
            max_length: int = 128
    ) -> List[Dict[str, Any]]:
        """
        批量句子纠错

        :param sentences: 句子文本列表
        :param return_format: 返回格式，'legacy' 或 'standard'
        :param max_length: 长文本切分长度（用于内部处理）
        :return: list of {'source': 'src', 'target': 'trg', 'errors': [...]}
        """
        results = []
        for sentence in sentences:
            # 处理长文本切分
            if len(sentence) > max_length:
                result = self._correct_long_text(sentence, max_length, return_format)
            else:
                result = self.correct(sentence, return_format=return_format)
            results.append(result)
        return results

    def _correct_long_text(
            self,
            sentence: str,
            max_length: int,
            return_format: str
    ) -> Dict[str, Any]:
        """
        处理长文本：切分后分别纠错，再合并结果

        :param sentence: 长文本
        :param max_length: 切分长度
        :param return_format: 返回格式
        :return: 纠错结果
        """
        from pycorrector.utils.tokenizer import split_text_into_sentences_by_length

        # 切分长文本
        segments = split_text_into_sentences_by_length(sentence, max_length)

        all_standard_errors = []
        final_target_parts = []
        current_offset = 0

        for segment_text, segment_offset in segments:
            # 纠错每个片段
            result = self.correct(segment_text, return_format='standard')
            final_target_parts.append(result['target'])

            # 调整错误坐标并合并
            if result['errors']:
                segment_errors = [StandardError.from_dict(e) for e in result['errors']]
                # 调整坐标到原文位置
                adjusted_errors = adjust_error_positions(segment_errors, segment_offset)
                all_standard_errors.extend(adjusted_errors)

        # 合并目标文本
        final_target = ''.join(final_target_parts)

        # 合并错误（处理重叠）
        merged_errors = merge_errors(sentence, [all_standard_errors])

        # 根据 return_format 返回
        if return_format == 'standard':
            errors = [e.to_dict() for e in merged_errors]
        else:
            from pycorrector.utils.error_utils import standard_to_legacy
            errors = standard_to_legacy(merged_errors)

        return {
            'source': sentence,
            'target': final_target,
            'errors': errors
        }


if __name__ == '__main__':
    # 测试混合纠错器
    print("Testing HybridCorrector...")

    # 创建混淆集
    confusion_dict = {
        '因该': '应该',
        '让坐': '让座',
    }

    # 初始化混合纠错器
    corrector = HybridCorrector(
        custom_confusion_path_or_dict=confusion_dict,
        model_name='kenlm',
        lazy_load=True
    )

    # 测试句子
    test_sentences = [
        '少先队员因该为老人让坐',
        '今天天气很好',
        '他德语说的很好',
    ]

    print("\n=== Legacy Format ===")
    for sent in test_sentences:
        result = corrector.correct(sent, return_format='legacy')
        print(f"Source: {result['source']}")
        print(f"Target: {result['target']}")
        print(f"Errors: {result['errors']}")
        print()

    print("\n=== Standard Format ===")
    for sent in test_sentences:
        result = corrector.correct(sent, return_format='standard')
        print(f"Source: {result['source']}")
        print(f"Target: {result['target']}")
        print(f"Errors: {result['errors']}")
        print()
