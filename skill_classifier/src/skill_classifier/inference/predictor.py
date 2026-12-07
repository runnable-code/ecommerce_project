"""技能码推理：加载基座 + LoRA 适配器，约束解码到 6 个标签。

约束解码使用 ``PrefixConstrainedLogitsProcessor`` 的前缀树实现，保证模型
不会输出标签以外的内容；置信度取标签 token 的几何平均概率。
"""

import math
from dataclasses import dataclass
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PrefixConstrainedLogitsProcessor

from ..labels import LABELS
from ..prompts import SYSTEM_PROMPT, build_prompt

_END = "__end__"


@dataclass(frozen=True, slots=True)
class Prediction:
    skill_code: str
    confidence: float
    raw_text: str


class _LabelTrie:
    """把 6 个标签的 token 序列建成前缀树，供约束解码使用。"""

    def __init__(self, tokenizer: Any, labels: tuple[str, ...] = tuple(label.value for label in LABELS)):
        self._root: dict[Any, Any] = {}
        self._eos_token_id = tokenizer.eos_token_id
        for label in labels:
            for variant in {label, f" {label}", f"\n{label}"}:
                token_ids = tokenizer.encode(variant, add_special_tokens=False)
                node = self._root
                for token_id in token_ids:
                    node = node.setdefault(int(token_id), {})
                node[_END] = True

    def allowed_tokens(self, generated_ids: list[int]) -> list[int]:
        node = self._root
        for token_id in generated_ids:
            node = node.get(token_id)
            if node is None:
                return [self._eos_token_id]
        allowed = [token_id for token_id in node if token_id != _END]
        if node.get(_END):
            allowed.append(self._eos_token_id)
        return allowed or [self._eos_token_id]


class SkillPredictor:
    def __init__(
        self,
        base_model: str,
        adapter_path: str | None = None,
        *,
        device: str = "auto",
        max_new_tokens: int = 12,
    ):
        self._tokenizer = AutoTokenizer.from_pretrained(adapter_path or base_model, trust_remote_code=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, trust_remote_code=True)
        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        model.to(self._device)

        self._model = model
        self._max_new_tokens = max_new_tokens
        self._trie = _LabelTrie(self._tokenizer)

    def _build_chat_text(self, user_text: str, context: str | None = None) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(user_text, context)},
        ]
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # 兼容不支持 enable_thinking 参数的旧版 tokenizer。
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def predict(self, user_text: str, context: str | None = None) -> Prediction:
        chat_text = self._build_chat_text(user_text, context)
        inputs = self._tokenizer(chat_text, return_tensors="pt").to(self._device)
        prompt_length = inputs["input_ids"].shape[1]

        def prefix_allowed_tokens_fn(_batch_id: int, input_ids: torch.Tensor) -> list[int]:
            generated = input_ids[prompt_length:].tolist()
            return self._trie.allowed_tokens(generated)

        with torch.inference_mode():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                logits_processor=[PrefixConstrainedLogitsProcessor(prefix_allowed_tokens_fn, num_beams=1)],
                return_dict_in_generate=True,
                output_scores=True,
            )

        generated_ids = outputs.sequences[0, prompt_length:].tolist()
        raw_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        skill_code = self._parse_label(raw_text)
        confidence = self._confidence(generated_ids, outputs.scores)
        return Prediction(skill_code=skill_code, confidence=confidence, raw_text=raw_text)

    def _parse_label(self, raw_text: str) -> str:
        normalized = raw_text.strip().strip("\"'` \n\t")
        if normalized in {label.value for label in LABELS}:
            return normalized
        for label in LABELS:
            if label.value in normalized:
                return label.value
        return "none"

    def _confidence(self, generated_ids: list[int], scores: tuple[torch.Tensor, ...]) -> float:
        tokens = list(generated_ids)
        token_scores = list(scores)
        if tokens and tokens[-1] == self._tokenizer.eos_token_id:
            tokens = tokens[:-1]
            token_scores = token_scores[:-1]
        if not tokens or len(token_scores) != len(tokens):
            return 0.0

        log_probs = []
        for token_id, score in zip(tokens, token_scores, strict=True):
            log_probs.append(torch.log_softmax(score[0], dim=-1)[token_id].item())
        return math.exp(sum(log_probs) / len(log_probs))
