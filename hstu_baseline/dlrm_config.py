from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
from transformers import PretrainedConfig


@dataclass(frozen=True)
class DLRMDatasetConfig:
    num_users:int
    max_seqlen:int
    max_batch_size:int