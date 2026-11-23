from __future__ import annotations
# coding=utf-8
# Copyright 2022 The OpenBMB team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.machinery
import importlib.util
import random
import types
from typing import Any, Set
from typing import Callable
from typing import Dict
from typing import List
from typing import Union

import numpy as np
from numpy.typing import NDArray
from typing_extensions import TypedDict

from ..tokenizers.caterpillar_tokenizer import CaterpillarTokenizer, LlamaTokenizerWrapper, PreTrainedTokenizerFastWrapper, LlamaTokenizerFastWrapper
from ..utils.constants import SYSTEM

CaterpillarInputType = Union[str, Dict[str, "CaterpillarInputType"]]

class _TransformFuncDict(TypedDict):
    loader: importlib.machinery.SourceFileLoader
    module: types.ModuleType
    last_m: float


class CaterpillarBatch(TypedDict):
    inputs: NDArray[np.int32]
    length: NDArray[np.int32]
    context: NDArray[np.bool_]
    sample_ids: NDArray[np.int32]
    spans: NDArray[np.int32]
    target: NDArray[np.int32]
    task_ids: NDArray[np.int32]
    task_names: List[str]
    raw_data: List[Any]


def convert_data_to_id(tokenizer: Union[CaterpillarTokenizer, LlamaTokenizerWrapper], data: Any):
    """
    data: {
        'input': xxx,
        'output': xxx
    }
    """
    input_ids = unified_encode(tokenizer, data["input"])
    output_ids =  unified_encode(tokenizer, data["output"])
    ids = [tokenizer.bos_id] + input_ids + output_ids + [tokenizer.eos_id]
    ids = np.array(ids, dtype=np.int32)
    context = np.zeros((ids.shape[0],), dtype=np.int8)

    # context = 0 需要 target
    context[: len(input_ids) + 1] = 1
    return ids, context


def convert_conversation_data_to_id(tokenizer: Union[CaterpillarTokenizer, LlamaTokenizerWrapper], data: Any, predict_roles: Set,  use_system_prompt=True):
    """
    predict_roles: {'<AI>'}
    data: [
        ('<用户>', xxxx),
        ('<AI>', xxxx)
    ]
    """
    assert (set([i[0] for i in data]) & predict_roles)


    if SYSTEM and use_system_prompt:
        system = tokenizer.bos_token + SYSTEM + '\n'
    else:
        system = tokenizer.bos_token
    sys_idx = unified_encode(tokenizer, system)
    ret = system

    input_ids = [sys_idx] if sys_idx else []
    context = [np.ones((len(sys_idx),), dtype=np.int8)]

    for idx, (role, message) in enumerate(data):
        prefix = role
        # 最后一句加上 eos
        if idx == len(data)-1:
            message = message + tokenizer.eos_token

        prefix_ids = unified_encode(tokenizer, prefix)
        message_ids = unified_encode(tokenizer, message)

        input_ids.append(prefix_ids)

        input_ids.append(message_ids)
        context.append(np.ones((len(prefix_ids),), dtype=np.int8))

        if role in predict_roles:
            context.append(np.zeros((len(message_ids),), dtype=np.int8))
        else:
            context.append(np.ones((len(message_ids),), dtype=np.int8))

        ret += (prefix + message)

    ids = np.hstack(input_ids)
    context = np.hstack(context)

    return ids, context, ret


def unified_encode(tokenizer: Union[CaterpillarTokenizer, LlamaTokenizerWrapper, PreTrainedTokenizerFastWrapper], text: str):
    if isinstance(tokenizer, (LlamaTokenizerWrapper, LlamaTokenizerFastWrapper))  and tokenizer.add_bos_token:
        input_ids = tokenizer.encode(text)[1:]
    else:
        input_ids = tokenizer.encode(text)
    return input_ids