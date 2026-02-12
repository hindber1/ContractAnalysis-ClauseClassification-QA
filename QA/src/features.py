#transformation ML (le + important)
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Any

import numpy as np


def prepare_train_features(examples: Dict[str, list], tokenizer, max_length: int, doc_stride: int) -> Dict[str, Any]:
    """
    Tokenize + chunking + création start/end token positions.
    Stratégie SQuAD v2:
    - si no-answer => start=end=CLS
    - si answer pas dans chunk => start=end=CLS (pour ce chunk)
    """
    tokenized = tokenizer(
        examples["question"],
        examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    start_positions = []
    end_positions = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)

        seq_ids = tokenized.sequence_ids(i)
        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]

        # No-answer (SQuAD v2)
        if len(answers["answer_start"]) == 0:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        # On prend la 1ère réponse (simple baseline)
        start_char = int(answers["answer_start"][0])
        answer_text = answers["text"][0]
        end_char = start_char + len(answer_text)

        # Trouver la plage tokens du contexte dans ce feature
        token_start_index = 0
        while seq_ids[token_start_index] != 1:
            token_start_index += 1

        token_end_index = len(input_ids) - 1
        while seq_ids[token_end_index] != 1:
            token_end_index -= 1

        # Si la réponse n'est pas dans ce chunk => CLS
        if not (offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        # Sinon, aligner start token
        while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
            token_start_index += 1
        start_positions.append(token_start_index - 1)

        # Aligner end token
        while offsets[token_end_index][1] >= end_char:
            token_end_index -= 1
        end_positions.append(token_end_index + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized


def prepare_eval_features(examples: Dict[str, list], tokenizer, max_length: int, doc_stride: int) -> Dict[str, Any]:
    """
    Tokenize + chunking, mais on garde:
    - example_id pour regrouper les chunks d'un même exemple
    - offset_mapping nettoyé (None pour tokens hors contexte)
    """
    tokenized = tokenizer(
        examples["question"],
        examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    tokenized["example_id"] = []

    cleaned_offsets = []
    for i, offsets in enumerate(tokenized["offset_mapping"]):
        seq_ids = tokenized.sequence_ids(i)
        sample_index = sample_mapping[i]
        tokenized["example_id"].append(examples["id"][sample_index])

        # offsets seulement pour tokens du contexte
        new_offsets = []
        for k, o in enumerate(offsets):
            new_offsets.append(o if seq_ids[k] == 1 else None)
        cleaned_offsets.append(new_offsets)

    tokenized["offset_mapping"] = cleaned_offsets
    return tokenized


def postprocess_qa_predictions_threshold(
    examples,
    features,
    raw_predictions,
    tokenizer,
    threshold: float = 0.0,
    n_best_size: int = 20,
    max_answer_length: int = 200,
) -> Dict[str, str]:
    """
    Convertit logits -> texte final (SQuAD v2)
    decision:
      answer si best_score > best_null_score + threshold
      sinon ""
    """
    all_start_logits, all_end_logits = raw_predictions

    example_id_to_index = {ex["id"]: i for i, ex in enumerate(examples)}
    features_per_example = defaultdict(list)
    for i, f in enumerate(features):
        features_per_example[example_id_to_index[f["example_id"]]].append(i)

    final_predictions = {}

    for example_index, example in enumerate(examples):
        context = example["context"]
        feature_indices = features_per_example[example_index]

        best_score = -1e18
        best_answer = ""
        best_null_score = -1e18

        for fi in feature_indices:
            start_logits = all_start_logits[fi]
            end_logits = all_end_logits[fi]
            offsets = features[fi]["offset_mapping"]
            input_ids = features[fi]["input_ids"]
            cls_index = input_ids.index(tokenizer.cls_token_id)

            null_score = float(start_logits[cls_index] + end_logits[cls_index])
            if null_score > best_null_score:
                best_null_score = null_score

            start_indexes = np.argsort(start_logits)[-n_best_size:][::-1]
            end_indexes = np.argsort(end_logits)[-n_best_size:][::-1]

            for s in start_indexes:
                for e in end_indexes:
                    if s >= len(offsets) or e >= len(offsets):
                        continue
                    if offsets[s] is None or offsets[e] is None:
                        continue
                    if e < s:
                        continue
                    if (e - s + 1) > max_answer_length:
                        continue

                    start_char, end_char = offsets[s][0], offsets[e][1]
                    pred_text = context[start_char:end_char]
                    score = float(start_logits[s] + end_logits[e])

                    if score > best_score:
                        best_score = score
                        best_answer = pred_text

        final_predictions[example["id"]] = best_answer if best_score > (best_null_score + threshold) else ""

    return final_predictions
