# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 命令行工具，支持多种模型选择和输出格式
"""

import argparse
import json
import sys

sys.path.append('..')
from pycorrector import Corrector, ConfusionCorrector, MacBertCorrector, T5Corrector, GptCorrector
from pycorrector.hybrid_corrector import HybridCorrector


def get_corrector(model: str, **kwargs):
    """
    根据模型名称获取纠错器实例
    
    Args:
        model: 模型名称，可选 'kenlm', 'macbert', 't5', 'gpt', 'hybrid', 'confusion'
        **kwargs: 模型初始化参数
    
    Returns:
        纠错器实例
    """
    model = model.lower()
    
    if model == 'kenlm':
        return Corrector(**kwargs)
    elif model == 'macbert':
        return MacBertCorrector(**kwargs)
    elif model == 't5':
        return T5Corrector(**kwargs)
    elif model == 'gpt':
        return GptCorrector(**kwargs)
    elif model == 'hybrid':
        return HybridCorrector(**kwargs)
    elif model == 'confusion':
        return ConfusionCorrector(kwargs.get('custom_confusion_path_or_dict', ''))
    else:
        raise ValueError(f"Unknown model: {model}. Choose from: kenlm, macbert, t5, gpt, hybrid, confusion")


def format_output(result, output_format: str, use_jsonl: bool):
    """
    格式化输出结果
    
    Args:
        result: 纠错结果字典
        output_format: 输出格式，'legacy' 或 'standard'
        use_jsonl: 是否使用 JSONL 格式
    
    Returns:
        格式化后的字符串
    """
    if use_jsonl:
        return json.dumps(result, ensure_ascii=False)
    else:
        source = result.get('source', '')
        target = result.get('target', '')
        errors = result.get('errors', [])
        
        output = f"原文: {source}\n纠正: {target}"
        if errors:
            output += f"\n错误: {errors}"
        return output


def main(**kwargs):
    """
    Cmd script of correct. Input text file, output corrected text file.
    :param kwargs: 
        - input: 输入文件路径
        - output: 输出文件路径
        - model: 模型类型
        - format: 输出格式
        - jsonl: 是否使用 JSONL 格式
        - detail: 是否显示详细信息
        - no_char: 是否禁用字符级检测
    """
    model = kwargs.get('model', 'kenlm')
    output_format = kwargs.get('format', 'legacy')
    use_jsonl = kwargs.get('jsonl', False)
    detail = kwargs.get('detail', False)
    no_char = kwargs.get('no_char', False)
    
    corrector_kwargs = {}
    if no_char and model == 'kenlm':
        corrector_kwargs['enable_char_error'] = False
    
    m = get_corrector(model, **corrector_kwargs)
    if no_char and model == 'kenlm' and hasattr(m, 'enable_char_error'):
        m.enable_char_error(enable=False)
        print('disable char error detect.')
    
    count = 0
    with open(kwargs['input'], 'r', encoding='utf-8') as fr, open(kwargs['output'], 'w', encoding='utf-8') as fw:
        for line in fr:
            line = line.strip()
            if not line:
                continue
            
            corrected_dict = m.correct(line, return_format=output_format)
            count += 1
            
            if use_jsonl:
                output = format_output(corrected_dict, output_format, True)
                fw.write(output + '\n')
            else:
                corrected_sent = corrected_dict.get('target', '')
                errors = corrected_dict.get('errors', '')
                
                if detail and errors:
                    r = f"{corrected_sent}\t{errors}"
                else:
                    r = corrected_sent
                
                fw.write(f"{line}\t{r}\n")
        
        print(f'{count} lines in output')


def run():
    parser = argparse.ArgumentParser(
        description='中文文本纠错命令行工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 使用 kenlm 模型纠错
  python -m pycorrector input.txt -o output.txt
  
  # 使用 macbert 模型
  python -m pycorrector input.txt -o output.txt --model macbert
  
  # 使用混合纠错流水线
  python -m pycorrector input.txt -o output.txt --model hybrid
  
  # 输出标准格式错误
  python -m pycorrector input.txt -o output.txt --format standard
  
  # 输出 JSONL 格式
  python -m pycorrector input.txt -o output.txt --jsonl
  
  # 组合使用
  python -m pycorrector input.txt -o output.txt --model t5 --format standard --jsonl
        '''
    )
    parser.add_argument('input', type=str,
                        help='输入文件路径，文件编码需为 UTF-8，每行一个句子')
    parser.add_argument('-o', '--output', type=str, required=True,
                        help='输出文件路径')
    parser.add_argument('-m', '--model', type=str, default='kenlm',
                        choices=['kenlm', 'macbert', 't5', 'gpt', 'hybrid', 'confusion'],
                        help='纠错模型类型 (默认: kenlm)')
    parser.add_argument('-f', '--format', type=str, default='legacy',
                        choices=['legacy', 'standard'],
                        help='输出格式: legacy (三元组) 或 standard (标准格式) (默认: legacy)')
    parser.add_argument('--jsonl', action='store_true',
                        help='输出 JSONL 格式，每行一个 JSON 对象')
    parser.add_argument('-d', '--detail', action='store_true',
                        help='显示详细错误信息')
    parser.add_argument('-n', '--no_char', action='store_true',
                        help='禁用字符级错误检测 (仅 kenlm 模型)')
    args = parser.parse_args()
    print(args)
    main(**vars(args))


if __name__ == '__main__':
    run()
