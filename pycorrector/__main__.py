# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 命令行工具，支持多种模型和输出格式
"""

import argparse
import json
import sys

sys.path.append('..')
from pycorrector import Corrector, ConfusionCorrector, HybridCorrector


def create_corrector(model_name: str, **kwargs):
    """
    根据模型名称创建纠错器

    :param model_name: 模型名称
    :param kwargs: 额外参数
    :return: 纠错器实例
    """
    model_name = model_name.lower()

    if model_name == 'kenlm':
        return Corrector()
    elif model_name == 'macbert':
        from pycorrector import MacBertCorrector
        model_path = kwargs.get('model_path', 'shibing624/macbert4csc-base-chinese')
        return MacBertCorrector(model_name_or_path=model_path)
    elif model_name == 't5':
        from pycorrector import T5Corrector
        model_path = kwargs.get('model_path', 'shibing624/mengzi-t5-base-chinese-correction')
        return T5Corrector(model_name_or_path=model_path)
    elif model_name == 'gpt':
        from pycorrector import GptCorrector
        model_path = kwargs.get('model_path', 'shibing624/chinese-text-correction-1.5b')
        return GptCorrector(model_name_or_path=model_path)
    elif model_name == 'convseq2seq':
        from pycorrector import ConvSeq2SeqCorrector
        return ConvSeq2SeqCorrector()
    elif model_name == 'hybrid':
        confusion_path = kwargs.get('confusion_path', '')
        sub_model = kwargs.get('sub_model', 'kenlm')
        return HybridCorrector(
            custom_confusion_path_or_dict=confusion_path,
            model_name=sub_model,
            lazy_load=True
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}. Supported: kenlm, macbert, t5, gpt, convseq2seq, hybrid")


def format_output(result: dict, output_format: str, detail: bool = False) -> str:
    """
    格式化输出结果

    :param result: 纠错结果字典
    :param output_format: 输出格式 'legacy' 或 'standard'
    :param detail: 是否显示详细信息
    :return: 格式化后的字符串
    """
    source = result.get('source', '')
    target = result.get('target', '')
    errors = result.get('errors', [])

    if detail:
        return f"{source}\t{target}\t{json.dumps(errors, ensure_ascii=False)}"
    else:
        return f"{source}\t{target}"


def format_jsonl(result: dict) -> str:
    """
    格式化为 JSONL 格式

    :param result: 纠错结果字典
    :return: JSON 字符串
    """
    return json.dumps(result, ensure_ascii=False)


def main(**kwargs):
    """
    主函数

    :param kwargs: 命令行参数
    """
    input_file = kwargs.get('input')
    output_file = kwargs.get('output')
    model_name = kwargs.get('model', 'kenlm')
    output_format = kwargs.get('format', 'legacy')
    use_jsonl = kwargs.get('jsonl', False)
    detail = kwargs.get('detail', False)
    no_char = kwargs.get('no_char', False)
    confusion_path = kwargs.get('confusion', '')
    sub_model = kwargs.get('sub_model', 'kenlm')
    model_path = kwargs.get('model_path', '')

    # 创建纠错器
    corrector_kwargs = {
        'confusion_path': confusion_path,
        'sub_model': sub_model,
        'model_path': model_path,
    }

    try:
        corrector = create_corrector(model_name, **corrector_kwargs)
    except Exception as e:
        print(f"Error creating corrector: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Using model: {model_name}")
    print(f"Output format: {output_format}")
    print(f"JSONL output: {use_jsonl}")
    if detail:
        print("Detail mode: enabled")

    count = 0
    with open(input_file, 'r', encoding='utf-8') as fr, open(output_file, 'w', encoding='utf-8') as fw:
        for line in fr:
            line = line.strip()
            if not line:
                continue

            try:
                # 调用纠错
                if model_name == 'kenlm' and no_char:
                    corrector.enable_char_error(enable=False)

                result = corrector.correct(line, return_format=output_format)
                count += 1

                # 格式化输出
                if use_jsonl:
                    fw.write(format_jsonl(result) + '\n')
                else:
                    fw.write(format_output(result, output_format, detail) + '\n')

            except Exception as e:
                print(f"Error processing line {count + 1}: {e}", file=sys.stderr)
                # 写入原文
                fw.write(line + '\n')

    print(f'{count} lines processed')


def run():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description='pycorrector: Chinese text correction tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Use kenlm model (default)
  python -m pycorrector input.txt -o output.txt

  # Use macbert model
  python -m pycorrector input.txt -o output.txt --model macbert

  # Use hybrid model with confusion set
  python -m pycorrector input.txt -o output.txt --model hybrid --confusion confusion.txt

  # Output in standard format with JSONL
  python -m pycorrector input.txt -o output.jsonl --format standard --jsonl

  # Show detailed error information
  python -m pycorrector input.txt -o output.txt --detail
        '''
    )

    parser.add_argument('input', type=str,
                        help='Input file path (UTF-8 encoded)')
    parser.add_argument('-o', '--output', type=str, required=True,
                        help='Output file path')
    parser.add_argument('-m', '--model', type=str, default='kenlm',
                        choices=['kenlm', 'macbert', 't5', 'gpt', 'convseq2seq', 'hybrid'],
                        help='Correction model to use (default: kenlm)')
    parser.add_argument('-f', '--format', type=str, default='legacy',
                        choices=['legacy', 'standard'],
                        help='Output format: legacy (tuple list) or standard (dict list)')
    parser.add_argument('--jsonl', action='store_true',
                        help='Output in JSONL format (one JSON object per line)')
    parser.add_argument('-d', '--detail', action='store_true',
                        help='Show detailed error information')
    parser.add_argument('-n', '--no_char', action='store_true',
                        help='Disable character error detection (kenlm model only)')
    parser.add_argument('--confusion', type=str, default='',
                        help='Path to custom confusion dictionary file')
    parser.add_argument('--sub_model', type=str, default='kenlm',
                        choices=['kenlm', 'macbert', 't5', 'gpt', 'convseq2seq'],
                        help='Sub-model for hybrid corrector (default: kenlm)')
    parser.add_argument('--model_path', type=str, default='',
                        help='Custom model path or name')

    args = parser.parse_args()
    print(args)
    main(**vars(args))


if __name__ == '__main__':
    run()
