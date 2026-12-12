"""Trainable BERT language encoder matching official CLASP preprocessing."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import AutoTokenizer, BertConfig, BertModel


def generate_subsentence_masks(
    input_ids: torch.Tensor, special_token_ids: Sequence[int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GroundingDINO/CLASP sub-sentence attention and reset position ids."""
    batch, length = input_ids.shape
    special = torch.zeros_like(input_ids, dtype=torch.bool)
    for token_id in special_token_ids:
        special |= input_ids == int(token_id)
    indices = torch.nonzero(special)
    attention = torch.eye(length, device=input_ids.device, dtype=torch.bool)[None].repeat(batch, 1, 1)
    position_ids = torch.zeros((batch, length), device=input_ids.device)
    previous_col = 0
    previous_row = -1
    for row_t, col_t in indices:
        row, col = int(row_t), int(col_t)
        if row != previous_row:
            previous_col = 0
            previous_row = row
        if col == 0 or col == length - 1:
            attention[row, col, col] = True
            position_ids[row, col] = 0
        else:
            attention[row, previous_col + 1:col + 1, previous_col + 1:col + 1] = True
            position_ids[row, previous_col + 1:col + 1] = torch.arange(
                0, col - previous_col, device=input_ids.device
            )
        previous_col = col
    return attention, position_ids.long()


class LangEncoder(nn.Module):
    """Official CLASP BERT (last hidden layer) plus a 768→d_model linear map."""

    def __init__(self, bert_path: str, d_model: int = 256, max_length: int = 256):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(bert_path, use_fast=True)
        config = BertConfig.from_pretrained(bert_path)
        self.bert = BertModel.from_pretrained(
            bert_path, add_pooling_layer=True, config=config
        )
        self.proj = nn.Linear(config.hidden_size, d_model, bias=True)
        self.max_length = int(max_length)
        self.special_token_ids = self.tokenizer.convert_tokens_to_ids(
            ["[CLS]", "[SEP]", ".", "?"]
        )

    def encode(self, texts: List[str], device: torch.device) -> Dict[str, torch.Tensor]:
        tokenized = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="longest",
            truncation=True,
            return_special_tokens_mask=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = tokenized.pop("offset_mapping")
        tokenized = {key: value.to(device) for key, value in tokenized.items()}
        attention, position_ids = generate_subsentence_masks(
            tokenized["input_ids"], self.special_token_ids
        )
        output = self.bert(
            input_ids=tokenized["input_ids"],
            attention_mask=attention,
            position_ids=position_ids,
            token_type_ids=tokenized.get("token_type_ids"),
            output_hidden_states=True,
        )
        return {
            "embedded": self.proj(output.hidden_states[-1]),
            "masks": attention,
            "position_ids": position_ids,
            "text_token_mask": tokenized["attention_mask"].bool(),
            "input_ids": tokenized["input_ids"],
            "offsets": offsets,
        }

    @staticmethod
    def build_positive_map(
        offsets: torch.Tensor,
        num_texts: int,
        spans: List[Tuple[int, int]],
        text_indices: List[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Return official-shaped [num_texts, tokens, phrases] positive map."""
        token_count = int(offsets.shape[1])
        result = torch.zeros(
            (num_texts, token_count, len(spans)), dtype=torch.bool, device=device
        )
        for phrase_id, ((begin, end), text_id) in enumerate(zip(spans, text_indices)):
            if not 0 <= text_id < num_texts:
                raise IndexError(f"text index {text_id} outside [0,{num_texts})")
            for token_id, (left, right) in enumerate(offsets[text_id].tolist()):
                if right > left and max(left, int(begin)) < min(right, int(end)):
                    result[text_id, token_id, phrase_id] = True
        return result
