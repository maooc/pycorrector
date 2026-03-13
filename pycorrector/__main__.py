# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 
"""

import argparse
import json
import sys

sys.path.append('..')
from pycorrector import Corrector, HybridCorrector


def main(**kwargs):
    """
    Cmd script of correct. Input text file, output corrected text file.
    :param kwargs: input, a text file object that will be read from. Should contain utf-8 sentence per line
    :param output: a text file object where parsed output will be written. Parsed output will be similar to CSV data
    :type input: text file object in read mode
    :type output: text file object in write mode
    :return:
    """
    model_name = kwargs['model'] if 'model' in kwargs else 'kenlm'
    format_type = kwargs['format'] if 'format' in kwargs else 'legacy'
    jsonl = kwargs['jsonl'] if 'jsonl' in kwargs else False
    
    # 初始化纠错器
    if model_name == 'hybrid':
        m = HybridCorrector(model_name='kenlm')  # 默认使用kenlm作为混合模型
    elif model_name == 'kenlm':
        m = Corrector()
        no_char = kwargs['no_char'] if 'no_char' in kwargs else False
        if no_char:
            m.enable_char_error(enable=False)
            print('disable char error detect.')
    elif model_name in ['macbert', 't5', 'gpt']:
        m = HybridCorrector(model_name=model_name)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    detail = kwargs['detail'] if 'detail' in kwargs else False
    count = 0
    with open(kwargs['input'], 'r', encoding='utf-8') as fr, open(kwargs['output'], 'w', encoding='utf-8') as fw:
        for line in fr:
            line = line.strip()
            corrected_dict = m.correct(line, return_format=format_type)
            count += 1
            
            if jsonl:
                # 输出JSONL格式
                fw.write(json.dumps(corrected_dict, ensure_ascii=False) + '\n')
            else:
                # 保持原有输出风格
                corrected_sent = corrected_dict.get('target', '')
                errors = corrected_dict.get('errors', '')
                r = corrected_sent
                if errors and detail:
                    r = corrected_sent + '\t' + str(errors)
                fw.write(line + '\t' + r + '\n')
        print('{} lines in output'.format(count))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=str,
                        help='the input file path, file encode need utf-8.')
    parser.add_argument('-o', '--output', type=str, required=True,
                        help='the output file path.')
    parser.add_argument('-n', '--no_char', action="store_true", help='disable char detect mode.')
    parser.add_argument('-d', '--detail', action="store_true", help='print detail info')
    parser.add_argument('-m', '--model', type=str, default='kenlm',
                        choices=['kenlm', 'macbert', 't5', 'gpt', 'hybrid'],
                        help='model name, default is kenlm')
    parser.add_argument('-f', '--format', type=str, default='legacy',
                        choices=['legacy', 'standard'],
                        help='output format, default is legacy')
    parser.add_argument('--jsonl', action="store_true", help='output jsonl format')
    args = parser.parse_args()
    print(args)
    main(**vars(args))


if __name__ == '__main__':
    run()
