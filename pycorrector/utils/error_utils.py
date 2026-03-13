# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 
"""

import difflib


def get_errors(corrected_text, origin_text, return_format='legacy'):
    """Get errors between corrected text and origin text
    
    Args:
        corrected_text: str, corrected text
        origin_text: str, original text
        return_format: str, 'legacy' or 'standard'
            'legacy': return errors as [(error_word, correct_word, position), ...]
            'standard': return errors as [{'type': 'replace/insert/delete', 'start': int, 'end': int, 'wrong': str, 'correct': str}, ...]
    
    Returns:
        tuple: (new_corrected_text, errors)
    """
    legacy_errors = []
    standard_errors = []
    unk_tokens = [' ', '“', '”', '‘', '’', '琊', '\n', '…', '擤', '\t', '玕', '']

    s = difflib.SequenceMatcher(None, origin_text, corrected_text)
    new_corrected_text = ""
    for tag, i1, i2, j1, j2 in s.get_opcodes():
        if tag == 'replace':
            wrong = origin_text[i1:i2]
            correct = corrected_text[j1:j2]
            # Filter out unknown tokens
            filtered_wrong = ''.join([c for c in wrong if c not in unk_tokens])
            filtered_correct = ''.join([c for c in correct if c not in unk_tokens])
            if filtered_wrong and filtered_correct:
                # For standard format
                standard_errors.append({
                    'type': 'replace',
                    'start': i1,
                    'end': i2,
                    'wrong': filtered_wrong,
                    'correct': filtered_correct
                })
                # For legacy format
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    if origin_text[i] not in unk_tokens and corrected_text[j] not in unk_tokens:
                        legacy_errors.append((origin_text[i], corrected_text[j], i))
            new_corrected_text += corrected_text[j1:j2]
        elif tag == 'delete':
            wrong = origin_text[i1:i2]
            # Filter out unknown tokens
            filtered_wrong = ''.join([c for c in wrong if c not in unk_tokens])
            if filtered_wrong:
                # For standard format
                standard_errors.append({
                    'type': 'delete',
                    'start': i1,
                    'end': i2,
                    'wrong': filtered_wrong,
                    'correct': ''
                })
                # For legacy format
                for i in range(i1, i2):
                    if origin_text[i] not in unk_tokens:
                        legacy_errors.append((origin_text[i], '', i))
            # 不拼接被删除的字符
        elif tag == 'insert':
            correct = corrected_text[j1:j2]
            # Filter out unknown tokens
            filtered_correct = ''.join([c for c in correct if c not in unk_tokens])
            if filtered_correct:
                # For standard format
                standard_errors.append({
                    'type': 'insert',
                    'start': i1,
                    'end': i1,
                    'wrong': '',
                    'correct': filtered_correct
                })
                # For legacy format
                # Note: In legacy format, insert position is based on corrected text
                # This is a known issue but we need to maintain compatibility
                for j in range(j1, j2):
                    if corrected_text[j] not in unk_tokens:
                        legacy_errors.append(('', corrected_text[j], j))
            new_corrected_text += corrected_text[j1:j2]
        elif tag == 'equal':
            new_corrected_text += origin_text[i1:i2]

    # Sort errors by position
    legacy_errors = sorted(legacy_errors, key=lambda x: x[2])
    standard_errors = sorted(standard_errors, key=lambda x: x['start'])

    if return_format == 'standard':
        return new_corrected_text, standard_errors
    else:
        return new_corrected_text, legacy_errors


def standard_to_legacy(errors):
    """Convert standard errors to legacy format
    
    Args:
        errors: list of standard error dicts
    
    Returns:
        list of legacy error tuples
    """
    legacy_errors = []
    for error in errors:
        if error['type'] == 'replace':
            for i in range(error['start'], error['end']):
                if i - error['start'] < len(error['wrong']) and i - error['start'] < len(error['correct']):
                    legacy_errors.append((error['wrong'][i - error['start']], error['correct'][i - error['start']], i))
        elif error['type'] == 'delete':
            for i in range(error['start'], error['end']):
                if i - error['start'] < len(error['wrong']):
                    legacy_errors.append((error['wrong'][i - error['start']], '', i))
        elif error['type'] == 'insert':
            # Note: In legacy format, insert position is based on corrected text
            # This is a known issue but we need to maintain compatibility
            for j, c in enumerate(error['correct']):
                legacy_errors.append(('', c, error['start'] + j))
    return sorted(legacy_errors, key=lambda x: x[2])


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
        ('部分优先权：', '\t部分优先权：'),
        ('我不想看琅琊榜', '我不唉"看 琅擤琊榜"'),
        ('我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡', '我喜欢吃鸡，公鸡、母鸡、白白切鸡、乌鸡、紫燕鸡'),  # 多字
        ('他德语说的很好', '他德德语说的很好'),  # 多字
        ('他德语说的很好', '他语说的很好'),  # 少字
        ('我喜欢吃鸡，公鸡、母鸡、白切鸡、乌鸡、紫燕鸡', '我喜欢吃鸡，公鸡、母鸡、切鸡、乌鸡、紫燕鸡'),  # 少字
    ]
    for pair in sentence_pairs:
        print(f"Original: {pair[0]}")
        print(f"Corrected: {pair[1]}")
        
        # Test legacy format
        new_corrected_text, legacy_errors = get_errors(pair[1], pair[0], return_format='legacy')
        print(f"Legacy errors: {legacy_errors}")
        
        # Test standard format
        new_corrected_text, standard_errors = get_errors(pair[1], pair[0], return_format='standard')
        print(f"Standard errors: {standard_errors}")
        
        # Test conversion
        converted_errors = standard_to_legacy(standard_errors)
        print(f"Converted to legacy: {converted_errors}")
        
        print('--' * 42 + '\n')
