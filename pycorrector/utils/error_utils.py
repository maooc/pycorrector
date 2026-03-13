# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 错误处理工具，支持标准错误格式和 legacy 格式
"""

import difflib
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class ErrorType(Enum):
    """错误类型枚举"""
    REPLACE = "replace"  # 替换错误
    INSERT = "insert"    # 插入错误（多字）
    DELETE = "delete"    # 删除错误（少字）


@dataclass
class StandardError:
    """标准错误格式"""
    type: str           # replace/insert/delete
    start: int          # 在原文中的起始位置（包含）
    end: int            # 在原文中的结束位置（不包含）
    wrong: str          # 错误文本
    correct: str        # 正确文本

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'type': self.type,
            'start': self.start,
            'end': self.end,
            'wrong': self.wrong,
            'correct': self.correct
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StandardError':
        """从字典创建"""
        return cls(
            type=data['type'],
            start=data['start'],
            end=data['end'],
            wrong=data['wrong'],
            correct=data['correct']
        )


def get_errors_standard(corrected_text: str, origin_text: str) -> Tuple[str, List[StandardError]]:
    """
    获取标准格式的错误列表

    规则：
    1. start/end 以原始 source 的字符下标为准，采用左闭右开区间
    2. replace: wrong 和 correct 都可能为多字符，start/end 对应 wrong 在原文中的位置
    3. insert: start=end=插入位置，wrong 为空字符串，correct 为插入内容
    4. delete: correct 为空字符串，start/end 对应被删除内容在原文中的位置

    :param corrected_text: 纠错后的文本
    :param origin_text: 原始文本
    :return: (new_corrected_text, list of StandardError)
    """
    errors = []
    unk_tokens = [' ', ' ', ' ', ' ', ' ', '琊', '\n', '…', '擤', '\t', '玕', '']

    s = difflib.SequenceMatcher(None, origin_text, corrected_text)
    new_corrected_text = ""
    offset = 0  # 用于处理插入时的位置偏移

    for tag, i1, i2, j1, j2 in s.get_opcodes():
        if tag == 'replace':
            wrong = origin_text[i1:i2]
            correct = corrected_text[j1:j2]
            # 过滤掉 unk_tokens
            if not all(c in unk_tokens for c in wrong) and not all(c in unk_tokens for c in correct):
                errors.append(StandardError(
                    type=ErrorType.REPLACE.value,
                    start=i1,
                    end=i2,
                    wrong=wrong,
                    correct=correct
                ))
            new_corrected_text += corrected_text[j1:j2]

        elif tag == 'delete':
            wrong = origin_text[i1:i2]
            if not all(c in unk_tokens for c in wrong):
                errors.append(StandardError(
                    type=ErrorType.DELETE.value,
                    start=i1,
                    end=i2,
                    wrong=wrong,
                    correct=''
                ))
            # 删除操作不添加内容到 new_corrected_text

        elif tag == 'insert':
            correct = corrected_text[j1:j2]
            if not all(c in unk_tokens for c in correct):
                errors.append(StandardError(
                    type=ErrorType.INSERT.value,
                    start=i1,  # 插入位置（等于 end）
                    end=i1,
                    wrong='',
                    correct=correct
                ))
            new_corrected_text += corrected_text[j1:j2]

        elif tag == 'equal':
            new_corrected_text += origin_text[i1:i2]

    # 按 start 位置排序
    errors = sorted(errors, key=lambda x: (x.start, x.end))
    return new_corrected_text, errors


def standard_to_legacy(errors: List[StandardError]) -> List[Tuple[str, str, int]]:
    """
    将标准错误格式转换为 legacy 格式 (wrong, correct, position)

    转换规则：
    - replace: 每个字符单独一个错误，position 为字符位置
    - insert: 整个插入内容作为一个错误，position 为插入位置
    - delete: 每个字符单独一个错误，position 为字符位置

    :param errors: 标准错误列表
    :return: legacy 格式错误列表 [(wrong, correct, position), ...]
    """
    legacy_errors = []

    for err in errors:
        if err.type == ErrorType.REPLACE.value:
            # 替换错误：按字符对齐
            wrong_chars = list(err.wrong)
            correct_chars = list(err.correct)
            for i, (w, c) in enumerate(zip(wrong_chars, correct_chars)):
                legacy_errors.append((w, c, err.start + i))
            # 处理长度不一致的情况
            if len(wrong_chars) > len(correct_chars):
                # 多出的 wrong 作为 delete
                for i in range(len(correct_chars), len(wrong_chars)):
                    legacy_errors.append((wrong_chars[i], '', err.start + i))
            elif len(correct_chars) > len(wrong_chars):
                # 多出的 correct 作为 insert（放在最后一个位置）
                extra = ''.join(correct_chars[len(wrong_chars):])
                legacy_errors.append(('', extra, err.end))

        elif err.type == ErrorType.INSERT.value:
            # 插入错误：整个内容作为一个错误
            legacy_errors.append(('', err.correct, err.start))

        elif err.type == ErrorType.DELETE.value:
            # 删除错误：每个字符单独一个错误
            for i, w in enumerate(err.wrong):
                legacy_errors.append((w, '', err.start + i))

    # 按 position 排序
    legacy_errors = sorted(legacy_errors, key=lambda x: x[2])
    return legacy_errors


def legacy_to_standard(legacy_errors: List[Tuple[str, str, int]], source: str) -> List[StandardError]:
    """
    将 legacy 格式错误转换为标准格式

    :param legacy_errors: legacy 格式错误列表 [(wrong, correct, position), ...]
    :param source: 原始文本
    :return: 标准错误列表
    """
    if not legacy_errors:
        return []

    # 按 position 排序
    sorted_errors = sorted(legacy_errors, key=lambda x: x[2])

    errors = []
    i = 0
    while i < len(sorted_errors):
        wrong, correct, pos = sorted_errors[i]

        if wrong and correct:
            # replace 类型
            # 尝试合并连续的 replace
            wrong_parts = [wrong]
            correct_parts = [correct]
            end_pos = pos + 1

            j = i + 1
            while j < len(sorted_errors):
                next_wrong, next_correct, next_pos = sorted_errors[j]
                if next_pos == end_pos and next_wrong and next_correct:
                    wrong_parts.append(next_wrong)
                    correct_parts.append(next_correct)
                    end_pos = next_pos + 1
                    j += 1
                else:
                    break

            errors.append(StandardError(
                type=ErrorType.REPLACE.value,
                start=pos,
                end=end_pos,
                wrong=''.join(wrong_parts),
                correct=''.join(correct_parts)
            ))
            i = j

        elif not wrong and correct:
            # insert 类型
            errors.append(StandardError(
                type=ErrorType.INSERT.value,
                start=pos,
                end=pos,
                wrong='',
                correct=correct
            ))
            i += 1

        elif wrong and not correct:
            # delete 类型
            # 尝试合并连续的 delete
            wrong_parts = [wrong]
            end_pos = pos + 1

            j = i + 1
            while j < len(sorted_errors):
                next_wrong, next_correct, next_pos = sorted_errors[j]
                if next_pos == end_pos and next_wrong and not next_correct:
                    wrong_parts.append(next_wrong)
                    end_pos = next_pos + 1
                    j += 1
                else:
                    break

            errors.append(StandardError(
                type=ErrorType.DELETE.value,
                start=pos,
                end=end_pos,
                wrong=''.join(wrong_parts),
                correct=''
            ))
            i = j
        else:
            i += 1

    return errors


def get_errors(corrected_text: str, origin_text: str,
               return_format: str = 'legacy') -> Tuple[str, List]:
    """
    获取错误列表，支持 legacy 和 standard 两种格式

    :param corrected_text: 纠错后的文本
    :param origin_text: 原始文本
    :param return_format: 'legacy' 或 'standard'
    :return: (new_corrected_text, errors)
        - legacy 格式: errors 为 [(wrong, correct, position), ...]
        - standard 格式: errors 为 [StandardError, ...] 或 [dict, ...]
    """
    new_corrected_text, standard_errors = get_errors_standard(corrected_text, origin_text)

    if return_format == 'standard':
        return new_corrected_text, [e.to_dict() for e in standard_errors]
    else:  # legacy
        legacy_errors = standard_to_legacy(standard_errors)
        return new_corrected_text, legacy_errors


def merge_errors(source: str, errors_list: List[List[StandardError]]) -> List[StandardError]:
    """
    合并多个错误列表，处理重叠和冲突

    规则：
    1. 按 start 位置排序
    2. 重叠的错误取第一个（优先级高）
    3. 返回合并后的错误列表

    :param source: 原始文本
    :param errors_list: 多个错误列表
    :return: 合并后的错误列表
    """
    # 合并所有错误
    all_errors = []
    for errors in errors_list:
        all_errors.extend(errors)

    # 按 start 排序
    all_errors = sorted(all_errors, key=lambda x: (x.start, x.end))

    # 处理重叠
    merged = []
    for err in all_errors:
        if not merged:
            merged.append(err)
        else:
            last = merged[-1]
            # 检查是否重叠
            if err.start < last.end:
                # 有重叠，跳过当前错误（保留优先级高的）
                continue
            else:
                merged.append(err)

    return merged


def apply_errors(source: str, errors: List[StandardError]) -> str:
    """
    将错误应用到原文上，生成纠错后的文本

    :param source: 原始文本
    :param errors: 标准错误列表
    :return: 纠错后的文本
    """
    if not errors:
        return source

    # 按 start 降序排序（从后往前应用，避免位置偏移）
    sorted_errors = sorted(errors, key=lambda x: x.start, reverse=True)

    result = source
    for err in sorted_errors:
        if err.type == ErrorType.REPLACE.value:
            result = result[:err.start] + err.correct + result[err.end:]
        elif err.type == ErrorType.DELETE.value:
            result = result[:err.start] + result[err.end:]
        elif err.type == ErrorType.INSERT.value:
            result = result[:err.start] + err.correct + result[err.start:]

    return result


def adjust_error_positions(errors: List[StandardError], offset: int) -> List[StandardError]:
    """
    调整错误位置（用于长文本切分后的坐标回填）

    :param errors: 错误列表
    :param offset: 偏移量
    :return: 调整后的错误列表
    """
    adjusted = []
    for err in errors:
        adjusted.append(StandardError(
            type=err.type,
            start=err.start + offset,
            end=err.end + offset,
            wrong=err.wrong,
            correct=err.correct
        ))
    return adjusted


if __name__ == '__main__':
    # 测试用例
    sentence_pairs = [
        ('内容提要在知识产权学科领域里', '内容提要——在知识产权学科领域里'),
        ('首金得主杨倩、三跳满分的全红婵、举重纪录创造者李雯雯00后选手闪亮奥运舞台。',
         '首金得主杨倩、三跳满分的全红婵、举重纪录创造者李雯雯……"00后"选手闪曜奥运舞台。'),
        ('现在银色的k2p是mtk还是博通啊？', '现在银色的K2P是MTK还是博通啊？'),
        ('u盘有送挂绳吗少先队员因该为老人让坐', 'U盘有送挂绳吗少先队员因该为老人让坐'),
        ('你说：怎么办？我怎么知道？', '你说："怎么办？"我怎么知道？'),
        ('我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡新的食谱', '我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡……新的食谱'),
        ('12.在对比文件中未公开的数值和对比文件中已经公开的中间值具有新颖性',
         '12.——对比文件中未公开的数值和对比文件中已经公开的中间值具有新颖性；'),
        ('三步检验法（三步检验标准）（三-steptest）：若要', '三步检验法（三步检验标准）（three-step test）：若要'),
        ('部分优先权：', '	部分优先权：'),
        ('我不想看琅琊榜', '我不唉"看 琅擤琊榜"'),
        ('我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡', '我喜欢吃鸡，公鸡、母鸡、白白切鸡、乌鸡、紫燕鸡'),  # 多字
        ('他德语说的很好', '他德德语说的很好'),  # 多字
        ('他德语说的很好', '他语说的很好'),  # 少字
        ('我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡', '我喜欢吃鸡，公鸡、母鸡、切鸡、乌鸡、紫燕鸡'),  # 少字
        # 连续多字符替换
        ('今天天气很好', '今日天气很好'),  # 连续替换
        ('这是一个测试', '这是个测试'),  # 删除
        ('这是个测试', '这是一个测试'),  # 插入
    ]

    print("=== Standard Format ===")
    for pair in sentence_pairs:
        new_corrected_text, errors = get_errors_standard(pair[1], pair[0])
        print(f"Source: {pair[0]}")
        print(f"Target: {pair[1]}")
        print(f"New Target: {new_corrected_text}")
        print(f"Errors: {[e.to_dict() for e in errors]}")
        print('--' * 42 + '\n')

    print("\n=== Legacy Format ===")
    for pair in sentence_pairs:
        new_corrected_text, errors = get_errors(pair[1], pair[0], return_format='legacy')
        print(f"Source: {pair[0]}")
        print(f"Target: {pair[1]}")
        print(f"Errors: {errors}")
        print('--' * 42 + '\n')
