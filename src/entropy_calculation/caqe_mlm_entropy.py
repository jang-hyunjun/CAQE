# src/emnlp_exp/information/caqe_mlm_entropy.py
import gc
from typing import Dict, List, Tuple, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def get_word_token_mapping_for_sentence(
    tokenizer,
    words: List[str],
    max_length: int = 512,
):
    """
    한 문장을 word list로 받은 뒤,
    각 word가 tokenizer에서 어떤 subword token index들로 쪼개졌는지 반환.

    Returns
    -------
    word_to_tokens:
        {word_index: [token_index1, token_index2, ...]}
    input_ids:
        tokenized input_ids, shape = (seq_len,)
    """
    max_len = min(getattr(tokenizer, "model_max_length", max_length), max_length)

    encoding = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
        padding=False,
    )

    word_ids = encoding.word_ids(0)

    word_to_tokens = {i: [] for i in range(len(words))}

    for tok_idx, word_idx in enumerate(word_ids):
        if word_idx is not None:
            word_to_tokens[word_idx].append(tok_idx)

    return word_to_tokens, encoding["input_ids"][0]


def entropy_from_logits(
    logits: torch.Tensor,
    tokenizer=None,
    exclude_special_tokens: bool = True,
    log_base: float = 2.0,
) -> float:
    """
    vocab logits에서 Shannon entropy 계산.

    H(p) = -sum_w p(w) log p(w)

    Parameters
    ----------
    logits:
        shape = (vocab_size,)
    tokenizer:
        special token id 제거할 때 사용
    exclude_special_tokens:
        True면 [CLS], [SEP], [PAD], [MASK] 등 special token 제외

    Returns
    -------
    entropy:
        float
    """

    if exclude_special_tokens and tokenizer is not None:
        special_ids = list(set(tokenizer.all_special_ids))
        special_ids = [
            i for i in special_ids
            if i is not None and i < scaled_logits.numel()
        ]

        if len(special_ids) > 0:
            scaled_logits = scaled_logits.clone()
            scaled_logits[special_ids] = -1e9

    log_probs = F.log_softmax(scaled_logits, dim=-1)
    probs = F.softmax(scaled_logits, dim=-1)

    entropy = -(probs * log_probs).sum()

    if log_base != np.e:
        entropy = entropy / np.log(log_base)

    return float(entropy.detach().cpu())


@torch.no_grad()
def compute_mlm_entropy(
    word_df,
    tokenizer,
    model,
    device: Union[str, torch.device] = "cuda",
    batch_size: int = 64,
    exclude_special_tokens: bool = True,
    max_length: int = 512,
    desc: str = "MLM entropy",
) -> Dict[float, Dict[Tuple[int, int], float]]:
    """
    계산 방식:
        1. item, sentence 단위로 문장을 구성
        2. 각 word 위치를 [MASK] 처리
        3. MLM logits에서 vocab entropy 계산
        4. 한 word가 여러 subword면 평균
        5. 결과를 {(item, zone): entropy} 형태로 반환

    Returns
    """


    device = torch.device(device)
    model = model.to(device)
    model.eval()

    if tokenizer.mask_token_id is None:
        raise ValueError("tokenizer.mask_token_id is None. MLM entropy requires a mask token.")

    required_cols = {"item", "zone", "sentence", "word_str"}
    missing = required_cols - set(word_df.columns)

    if missing:
        raise ValueError(f"word_df에 필요한 컬럼이 없습니다: {missing}")

    sentence_groups = (
        word_df
        .drop_duplicates(["item", "zone"])
        .groupby(["item", "sentence"], sort=False)
    )

    for (item_id, sent_id), group in tqdm(
        sentence_groups,
        leave=False,
        desc=desc,
    ):
        words = group["word_str"].astype(str).tolist()
        zones = group["zone"].tolist()

        word_to_tokens, input_ids = get_word_token_mapping_for_sentence(
            tokenizer=tokenizer,
            words=words,
            max_length=max_length,
        )

        input_ids = input_ids.to(device)

        masked_inputs = []
        meta = []

        for word_i, zone in enumerate(zones):
            token_indices = word_to_tokens.get(word_i, [])

            if len(token_indices) == 0:
                continue

            masked = input_ids.clone()

            for tok_idx in token_indices:
                masked[tok_idx] = tokenizer.mask_token_id

            masked_inputs.append(masked)
            meta.append((word_i, zone, token_indices))

        if len(masked_inputs) == 0:
            continue


        for b_start in range(0, len(masked_inputs), batch_size):
            batch_inputs = torch.stack(
                masked_inputs[b_start:b_start + batch_size]
            ).to(device)

            batch_meta = meta[b_start:b_start + batch_size]

            outputs = model(input_ids=batch_inputs)
            logits = outputs.logits

            for b_idx, (word_i, zone, token_indices) in enumerate(batch_meta):
                for tok_idx in token_indices:
                    logits_tok = logits[b_idx, tok_idx]

    return ent_res


def add_entropy_scores_to_word_df(
    word_df,
    score_map: Dict[Tuple[int, int], float],
    col_name: str,
):
    """
    {(item, zone): score} 형태의 entropy 결과를 word_df 컬럼으로 추가.
    """
    word_df = word_df.copy()

    word_df[col_name] = [
        score_map.get((item, zone), np.nan)
        for item, zone in zip(word_df["item"], word_df["zone"])
    ]

    return word_df


def cleanup_torch():
    """
    실험 하나 끝난 뒤 GPU 메모리 정리용.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()