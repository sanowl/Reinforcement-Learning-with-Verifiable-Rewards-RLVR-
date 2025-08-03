import os
import re
import json
import math
import time
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
from sympy.polys.polyoptions import Auto
import torch
from torch.cuda import temperature
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AdamW,
    get_linear_schedule_with_warmup,
)
import secrets


@dataclass
class ModelConfig:
    policy_model: str = "model_path"
    tokenzier: Optional[str] = None
    dtype: str = "bfloat16"
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.95
    device_map: str = "auto"


@dataclass
class TrainConfig:
    group_G: int = 16
    Ir: float = 5e-6
    weight_decay: float = 0.0
    warmup_steps: int = 100
    max_steps: int = 200
    save_every: int = 50
    log_every: int = 10
    grad_accum_steps: int = 1
    clip_grad_norm: float = 1.0
    batch_size_prompts: int = 2


@dataclass
class GRPOConfig:
    advantage_clip: Optional[float] = None
    beta_kl: float = 0.0
    ref_model: Optional[str] = None  # set to enable small KL to reference
    kl_scale_by_len: bool = True


@dataclass
class VerifyConfig:
    verifier_model: str = "deepseek-ai/DeepSeek-R1-0528-Qwen-3B"
    n_verifications: int = 3
    strategy: str = "majority"


@dataclass
class EvalConfig:
    K_values: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    group_G_eval: int = 1024


class PromptDataset:
    def __init__(self, path: str):
        # JSONL lines: {"id": str, "question": str, "answer": str}
        with open(path, "r", encoding="utf-8") as f:
            self.items = [json.loads(l) for l in f]

    def __len__(self):

        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def iter_batches(self, batch_size: int, shuffle=True):
        idxs = list(range(len(self)))
        if shuffle:
            secrets.SystemRandom().shuffle(idxs)
        for i in range(0, len(idxs), batch_size):
            yield [self.items[j] for j in idxs[i : i + batch_size]]


def format_reasoning_prompt(question: str) -> str:
    return (
        "You are a careful math reasoner. Solve step-by-step.\n"
        f"Question:\n{question}\n\n"
        "Think step by step. Conclude with 'Final Answer: <value>'.\n"
    )

def extract_final_answer(text: str) -> str:
    m = re.search(r"Final Answer:\s*(.+)", text, flags=re.IGNORECASE)
    return m.group(1).strip() if m else ""

def normalize_answer(x: str) -> str:
    return re.sub(r"\s+", "", x.strip().lower())

class Policy:
    def __init__(self, cfg: ModelConfig):
        self.tok = AutoTokenizer.from_pretrained(cfg.tokenizer or cfg.policy_model, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.policy_model,
            torch_dtype=getattr(torch, cfg.dtype),
            device_map=cfg.device_map
        )
        self.model.eval()
        self.cfg = cfg

    @torch.no_grad()
    def sample_group(self, prompt: str, G: int) -> List[Dict[str, Any]]:
        toks = self.tok([prompt]*G, return_tensors="pt", padding=True).to(self.model.device)
        out = self.model.generate(
            **toks,
            do_sample=True,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            max_new_tokens=self.cfg.max_new_tokens,
            pad_token_id=self.tok.eos_token_id
        )
        text = self.tok.batch_decode(out,skip_special_tokens=True)
        res = []
        for t in text:
            ans = extract_final_answer(t)
            res.append({"text": t, "cot": t, "answer": ans})
        return res
###############################################################################
# Verifier (LLM-as-a-CoT-Judge)
###############################################################################
VERIFIER_PROMPT = """You are an expert in mathematics and logical reasoning.
Your task is to evaluate the correctness of the reasoning and whether it is logically sound and complete.
Consider the following:

Problem:
{question}

Solution (Provided by another AI model):
{solution}

1) Check step-by-step correctness (computation, logic, concepts, completeness).
2) Even if the final answer is correct, mark 'no' if reasoning is flawed.
3) Answer strictly with a single line: \\boxed{yes} or \\boxed{no}.
"""
class Verifier:
    def __init__(self,cfg:VerifyConfig):
        self.cfg = cfg
        self.tok=AutoTokenizer.from_pretrained(cfg.verifier_model,use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.verifier_model,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        self.model.eval()
    @torch.no_grad()
    def judge(self,question:str,solution:str) -> bool:
        prompt = VERIFIER_PROMPT.format(question=question,solution=solution)
        toks = self.tok([prompt],return_tensors="pt",padding=True).to(self.model.device)
        gen = self.model.generate(
            **toks,
            do_sample=False,
            max_new_tokens = 128,
            pad_token_id=self.tok.eos_token_id
        )
        txt=self.tok.decode(gen[0],skip_special_tokens=True)
        return "\\boxed{yes}" in txt.lower()

    def judge_multi(self,question:str,solutions:List[str]) -> List[bool]:
        votes= []
        for _ in range(self.cfg.n_verifications):
            votes.append(self.judge(question,solutions))
        if self.cfg.strategy == "majority":
            return any(votes)
        elif self.cfg.strategy == "all":
            return all(votes)
        else:
            raise ValueError(f"Invalid strategy: {self.cfg.strategy}")
