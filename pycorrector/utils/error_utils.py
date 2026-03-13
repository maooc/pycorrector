# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 错误处理工具，支持标准格式和遗留格式的错误表示
"""

import difflib
from dataclasses import dataclass
from typing import List, Tuple, Optional, Union
from enum import Enum


class ErrorType(Enum):
    REPLACE = "replace"
    INSERT = "insert"
    DELETE = "delete"


@dataclass
class StandardError:
    """
    标准错误格式
    
    Attributes:
        type: 错误类型，取值为 'replace', 'insert', 'delete'
        start: 错误在原文中的起始位置（字符下标，左闭）
        end: 错误在原文中的结束位置（字符下标，右开）
        wrong: 原文中的错误内容（insert 时为空字符串）
        correct: 纠正后的内容（delete 时为空字符串）
    
    坐标规则：
        - start/end 以原始 source 的字符下标为准
        - 采用左闭右开区间 [start, end)
        - insert: start=end=插入位置，wrong=''
        - delete: correct=''
        - replace: wrong 和 correct 都非空
    """
    type: str
    start: int
    end: int
    wrong: str
    correct: str
    
    def __post_init__(self):
        if isinstance(self.type, ErrorType):
            self.type = self.type.value
    
    def to_dict(self) -> dict:
        return {
            'type': self.type,
            'start': self.start,
            'end': self.end,
            'wrong': self.wrong,
            'correct': self.correct
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> 'StandardError':
        return cls(
            type=d['type'],
            start=d['start'],
            end=d['end'],
            wrong=d['wrong'],
            correct=d['correct']
        )


LegacyError = Tuple[str, str, int]


UNK_TOKENS = {' ', '"', '"', ''', ''', '琊', '\n', '…', '擤', '\t', '玕', ''}


def get_errors(
    corrected_text: str,
    origin_text: str,
    return_format: str = "legacy"
) -> Union[Tuple[str, List[LegacyError]], Tuple[str, List[dict]]]:
    """
    获取纠错后的文本和错误列表
    
    Args:
        corrected_text: 纠正后的文本
        origin_text: 原始文本
        return_format: 返回格式，'legacy' 或 'standard'
            - legacy: 返回三元组列表 [(wrong, correct, position), ...]
            - standard: 返回字典列表 [{'type': ..., 'start': ..., ...}, ...]
    
    Returns:
        如果 return_format='legacy': (new_corrected_text, errors)
            errors: [(wrong, correct, position), ...]，position 是 wrong 在原文中的起始位置
        如果 return_format='standard': (new_corrected_text, errors)
            errors: List[dict]，每个字典包含 type, start, end, wrong, correct 字段
    
    Note:
        返回的 new_corrected_text 是经过过滤后的 corrected_text，
        去除了 UNK_TOKENS 中的特殊字符
    """
    standard_errors = get_standard_errors(corrected_text, origin_text)
    
    if return_format == "standard":
        new_corrected_text = build_corrected_text(origin_text, standard_errors)
        return new_corrected_text, errors_to_dict(standard_errors)
    else:
        legacy_errors = standard_to_legacy(standard_errors)
        new_corrected_text = build_corrected_text(origin_text, standard_errors)
        return new_corrected_text, legacy_errors


def get_standard_errors(corrected_text: str, origin_text: str) -> List[StandardError]:
    """
    获取标准格式的错误列表
    
    使用 difflib.SequenceMatcher 比较原文和纠正后的文本，
    生成标准化的错误列表，正确处理连续的 replace/insert/delete 操作。
    
    Args:
        corrected_text: 纠正后的文本
        origin_text: 原始文本
    
    Returns:
        List[StandardError]: 标准格式的错误列表，按 start 位置排序
    """
    errors = []
    s = difflib.SequenceMatcher(None, origin_text, corrected_text)
    
    for tag, i1, i2, j1, j2 in s.get_opcodes():
        if tag == 'equal':
            continue
        
        origin_segment = origin_text[i1:i2]
        corrected_segment = corrected_text[j1:j2]
        
        if tag == 'replace':
            if _should_skip_replace(origin_segment, corrected_segment):
                continue
            errors.append(StandardError(
                type=ErrorType.REPLACE.value,
                start=i1,
                end=i2,
                wrong=origin_segment,
                correct=corrected_segment
            ))
        
        elif tag == 'delete':
            if _should_skip_delete(origin_segment):
                continue
            errors.append(StandardError(
                type=ErrorType.DELETE.value,
                start=i1,
                end=i2,
                wrong=origin_segment,
                correct=''
            ))
        
        elif tag == 'insert':
            if _should_skip_insert(corrected_segment):
                continue
            errors.append(StandardError(
                type=ErrorType.INSERT.value,
                start=i1,
                end=i1,
                wrong='',
                correct=corrected_segment
            ))
    
    errors.sort(key=lambda e: e.start)
    return errors


def _should_skip_replace(origin_segment: str, corrected_segment: str) -> bool:
    """判断是否应该跳过该替换操作"""
    for c in origin_segment:
        if c not in UNK_TOKENS:
            return False
    for c in corrected_segment:
        if c not in UNK_TOKENS:
            return False
    return True


def _should_skip_delete(origin_segment: str) -> bool:
    """判断是否应该跳过该删除操作"""
    for c in origin_segment:
        if c not in UNK_TOKENS:
            return False
    return True


def _should_skip_insert(corrected_segment: str) -> bool:
    """判断是否应该跳过该插入操作"""
    for c in corrected_segment:
        if c not in UNK_TOKENS:
            return False
    return True


def build_corrected_text(origin_text: str, errors: List[StandardError]) -> str:
    """
    根据原文和错误列表构建纠正后的文本
    
    Args:
        origin_text: 原始文本
        errors: 标准格式的错误列表
    
    Returns:
        str: 纠正后的文本
    """
    if not errors:
        return origin_text
    
    result = []
    last_end = 0
    
    for error in errors:
        result.append(origin_text[last_end:error.start])
        result.append(error.correct)
        last_end = error.end
    
    result.append(origin_text[last_end:])
    return ''.join(result)


def standard_to_legacy(errors: List[StandardError]) -> List[LegacyError]:
    """
    将标准格式错误列表转换为遗留格式
    
    遗留格式: [(wrong, correct, position), ...]
    
    注意：
        - 对于 insert 类型，legacy 格式无法准确表示，position 会被设为 start（等于 end）
        - 对于 delete 类型，correct 为空字符串
        - 对于连续多字符的 replace，legacy 格式会保持原样（与旧版按单字符拆分不同）
    
    Args:
        errors: 标准格式的错误列表
    
    Returns:
        List[Tuple[str, str, int]]: 遗留格式的错误列表
    """
    legacy_errors = []
    for e in errors:
        legacy_errors.append((e.wrong, e.correct, e.start))
    return legacy_errors


def legacy_to_standard(
    errors: List[LegacyError],
    error_type: str = ErrorType.REPLACE.value
) -> List[StandardError]:
    """
    将遗留格式错误列表转换为标准格式
    
    遗留格式无法区分 replace/insert/delete，需要根据内容推断：
        - wrong 为空且 correct 非空: insert
        - wrong 非空且 correct 为空: delete
        - wrong 和 correct 都非空: replace
    
    Args:
        errors: 遗留格式的错误列表 [(wrong, correct, position), ...]
        error_type: 默认错误类型，当无法推断时使用
    
    Returns:
        List[StandardError]: 标准格式的错误列表
    """
    standard_errors = []
    for wrong, correct, position in errors:
        if not wrong and correct:
            etype = ErrorType.INSERT.value
            start, end = position, position
        elif wrong and not correct:
            etype = ErrorType.DELETE.value
            start, end = position, position + len(wrong)
        else:
            etype = ErrorType.REPLACE.value
            start, end = position, position + len(wrong)
        
        standard_errors.append(StandardError(
            type=etype,
            start=start,
            end=end,
            wrong=wrong,
            correct=correct
        ))
    return standard_errors


def merge_errors(errors: List[StandardError], source_text: str) -> List[StandardError]:
    """
    合并来自不同纠错器的错误列表
    
    合并规则：
        1. 按位置排序
        2. 对于重叠的错误，保留后一个（后处理的优先级更高）
        3. 确保坐标基于原始 source_text
    
    Args:
        errors: 待合并的错误列表
        source_text: 原始文本
    
    Returns:
        List[StandardError]: 合并后的错误列表
    """
    if not errors:
        return []
    
    errors = sorted(errors, key=lambda e: (e.start, e.end))
    merged = []
    
    for error in errors:
        if not merged:
            merged.append(error)
            continue
        
        last = merged[-1]
        if error.start < last.end:
            merged[-1] = error
        else:
            merged.append(error)
    
    return merged


def offset_errors(errors: List[StandardError], offset: int) -> List[StandardError]:
    """
    将错误列表的坐标偏移指定值
    
    用于长文本切分后，将子句的错误坐标回填到整段原文坐标系
    
    Args:
        errors: 错误列表
        offset: 偏移量
    
    Returns:
        List[StandardError]: 偏移后的错误列表
    """
    return [
        StandardError(
            type=e.type,
            start=e.start + offset,
            end=e.end + offset,
            wrong=e.wrong,
            correct=e.correct
        )
        for e in errors
    ]


def format_errors_legacy(errors: List[StandardError]) -> List[Tuple[str, str, int, int]]:
    """
    将标准格式转换为带区间的遗留格式
    
    某些旧代码使用四元组，这里提供兼容支持
    
    Args:
        errors: 标准格式的错误列表
    
    Returns:
        List[Tuple[str, str, int, int]]: 四元组列表
    """
    return [(e.wrong, e.correct, e.start, e.end) for e in errors]


def errors_to_dict(errors: List[StandardError]) -> List[dict]:
    """
    将 StandardError 对象列表转换为字典列表
    
    用于统一 standard 格式的输出，确保返回的是可序列化的字典列表
    
    Args:
        errors: StandardError 对象列表
    
    Returns:
        List[dict]: 字典列表，每个字典包含 type, start, end, wrong, correct 字段
    """
    return [e.to_dict() for e in errors]


def errors_from_dict(errors: List[dict]) -> List[StandardError]:
    """
    将字典列表转换为 StandardError 对象列表
    
    Args:
        errors: 字典列表
    
    Returns:
        List[StandardError]: StandardError 对象列表
    """
    return [StandardError.from_dict(e) for e in errors]


if __name__ == '__main__':
    sentence_pairs = [
        ('内容提要在知识产权学科领域里', '内容提要——在知识产权学科领域里'),
        ('首金得主杨倩、三跳满分的全红婵、举重纪录创造者李雯雯00后选手闪亮奥运舞台。',
         '首金得主杨倩、三跳满分的全红婵、举重纪录创造者李雯雯……"00后"选手闪曜奥运舞台。'),
        ('现在银色的k2p是mtk还是博通啊？', '现在银色的K2P是MTK还是博通啊？'),
        ('u盘有送挂绳吗少先队员因该为老人让坐', 'U盘有送挂绳吗少先队员因该为老人让坐'),
        ('你说：怎么办？我怎么知道？', '你说："怎么办？"我怎么知道？'),
        ('我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡新的食谱', '֍我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡……֍新的食谱'),
        ('12.在对比文件中未公开的数值和对比文件中已经公开的中间值具有新颖性',
         '12.——对比文件中未公开的数值和对比文件中已经公开的中间值具有新颖性；'),
        ('三步检验法（三步检验标准）（三-steptest）：若要', '三步检验法（三步检验标准）（three-step test）：若要'),
        ('部分优先权：', '	部分优先权：'),
        ('我不想看琅琊榜', '我不唉"看 琅擤琊榜"'),
        ('我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡', '我喜欢吃鸡，公鸡、母鸡、白白切鸡、乌鸡、紫燕鸡'),
        ('他德语说的很好', '他德德语说的很好'),
        ('他德语说的很好', '他语说的很好'),
        ('我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡', '我喜欢吃鸡，公鸡、母鸡、切鸡、乌鸡、紫燕鸡'),
    ]
    
    print("=" * 80)
    print("标准格式输出:")
    print("=" * 80)
    for origin, corrected in sentence_pairs:
        new_text, errors = get_errors(corrected, origin, return_format='standard')
        print(f"原文: {origin}")
        print(f"纠正: {new_text}")
        for e in errors:
            print(f"  [{e.type}] pos={e.start}-{e.end}: '{e.wrong}' -> '{e.correct}'")
        print('-' * 40)
    
    print("\n" + "=" * 80)
    print("遗留格式输出:")
    print("=" * 80)
    for origin, corrected in sentence_pairs:
        new_text, errors = get_errors(corrected, origin, return_format='legacy')
        print(f"原文: {origin}")
        print(f"纠正: {new_text}")
        print(f"  errors: {errors}")
        print('-' * 40)
