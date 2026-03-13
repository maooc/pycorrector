# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description:
"""

from pycorrector.version import __version__  # noqa, isort:skip
from pycorrector.corrector import Corrector
from pycorrector.confusion_corrector import ConfusionCorrector
from pycorrector.detector import Detector
from pycorrector.detector import USER_DATA_DIR
from pycorrector.en_spell_corrector import EnSpellCorrector
from pycorrector.proper_corrector import ProperCorrector
from pycorrector.utils import text_utils, tokenizer, io_utils, math_utils, evaluate_utils
from pycorrector.utils.evaluate_utils import eval_model_batch
from pycorrector.utils.get_file import get_file
from pycorrector.utils.text_utils import (
    get_homophones_by_char,
    get_homophones_by_pinyin,
    traditional2simplified,
    simplified2traditional,
)
from pycorrector.utils.error_utils import (
    get_errors,
    get_errors_standard,
    standard_to_legacy,
    legacy_to_standard,
    StandardError,
    ErrorType,
)

# 延迟导入需要 torch 的模块
def __getattr__(name):
    """延迟导入需要 torch 的模块，避免导入错误"""
    if name == 'DeepContextCorrector':
        from pycorrector.deepcontext.deepcontext_corrector import DeepContextCorrector
        return DeepContextCorrector
    elif name == 'ErnieCscCorrector':
        from pycorrector.ernie_csc.ernie_csc_corrector import ErnieCscCorrector
        return ErnieCscCorrector
    elif name == 'GptCorrector':
        from pycorrector.gpt.gpt_corrector import GptCorrector
        return GptCorrector
    elif name == 'HybridCorrector':
        from pycorrector.hybrid_corrector import HybridCorrector
        return HybridCorrector
    elif name == 'MacBertCorrector':
        from pycorrector.macbert.macbert_corrector import MacBertCorrector
        return MacBertCorrector
    elif name == 'ConvSeq2SeqCorrector':
        from pycorrector.seq2seq.conv_seq2seq_corrector import ConvSeq2SeqCorrector
        return ConvSeq2SeqCorrector
    elif name == 'T5Corrector':
        from pycorrector.t5.t5_corrector import T5Corrector
        return T5Corrector
    raise AttributeError(f"module 'pycorrector' has no attribute '{name}'")
