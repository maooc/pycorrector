# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 混淆集纠错，根据混淆集词典强制替换
功能：1）补充纠错对，提升召回率；2）对误杀加白，提升准确率
"""
import os
from typing import List

from loguru import logger


class ConfusionCorrector:
    def __init__(self, custom_confusion_path_or_dict=''):
        self.name = 'ConfusionCorrector'
        # 混淆集数据
        if isinstance(custom_confusion_path_or_dict, dict):
            self.custom_confusion = custom_confusion_path_or_dict
        elif isinstance(custom_confusion_path_or_dict, str):
            self.custom_confusion = self.load_custom_confusion_dict(custom_confusion_path_or_dict)
        else:
            raise ValueError('custom_confusion_path_or_dict must be dict or str.')
        try:
            from ahocorasick import Automaton
        except ImportError:
            logger.error('ahocorasick package not found. pip install pyahocorasick')
            raise ImportError('ahocorasick package not found. pip install pyahocorasick')
        self.automaton = Automaton()
        for idx, (err, truth) in enumerate(self.custom_confusion.items()):
            self.automaton.add_word(err, (idx, err, truth))
        self.automaton.make_automaton()
        logger.debug('Loaded confusion size: %d, make automaton done' % len(self.custom_confusion))

    @staticmethod
    def load_custom_confusion_dict(path):
        """
        加载自定义困惑集
        :param path:
        :return: dict, {variant: origin}, eg: {"交通先行": "交通限行"}
        """
        confusion = {}
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('#'):
                        continue
                    info = line.split()
                    if len(info) < 2:
                        continue
                    error = info[0]
                    truth = info[1]
                    confusion[error] = truth
        else:
            logger.warning('file not found.%s' % path)
        return confusion

    def correct(self, sentence: str, return_format: str = 'legacy'):
        """
        基于混淆集纠错
        :param sentence: str, 待纠错的文本
        :param return_format: str, 'legacy' or 'standard'
            'legacy': return errors as [(error_word, correct_word, position), ...]
            'standard': return errors as [{'type': 'replace/insert/delete', 'start': int, 'end': int, 'wrong': str, 'correct': str}, ...]
        :return: dict, {'source': 'src', 'target': 'trg', 'errors': [...]}
        """
        corrected_sentence = list(sentence)
        legacy_details = []
        for end_index, (idx, err, truth) in self.automaton.iter(sentence):
            start_index = end_index - len(err) + 1
            corrected_sentence[start_index:end_index + 1] = list(truth)
            legacy_details.append((err, truth, start_index))

        if return_format == 'standard':
            # Convert legacy details to standard format
            standard_details = []
            for wrong, correct, start in legacy_details:
                end = start + len(wrong)
                standard_details.append({
                    'type': 'replace',
                    'start': start,
                    'end': end,
                    'wrong': wrong,
                    'correct': correct
                })
            return {'source': sentence, 'target': ''.join(corrected_sentence), 'errors': standard_details}
        else:
            return {'source': sentence, 'target': ''.join(corrected_sentence), 'errors': legacy_details}

    def correct_batch(self, sentences: List[str], return_format: str = 'legacy'):
        """
        批量句子纠错
        :param sentences: 句子文本列表
        :param return_format: str, 'legacy' or 'standard'
        :return: list of {'source': 'src', 'target': 'trg', 'errors': [...]}
        """
        return [self.correct(s, return_format=return_format) for s in sentences]
