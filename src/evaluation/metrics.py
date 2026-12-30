import re
from collections import Counter
from typing import Dict, List


def normalize_answer(text: str) -> str:
    if not text:
        return ""

    cleaned = (
        text.lower()
        .replace("ي", "ی")
        .replace("ك", "ک")
        .replace("ۀ", "ه")
        .replace("\u200c", " ")
    )

    persian_digits = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
    cleaned = cleaned.translate(persian_digits)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def exact_match_score(prediction: str, reference: str) -> float:
    return (
        1.0
        if normalize_answer(prediction) == normalize_answer(reference)
        else 0.0
    )


def token_f1_score(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def _lcs_length(seq_a: List[str], seq_b: List[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return 0

    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if seq_a[i - 1] == seq_b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp

    return dp[n]


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    lcs = _lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0

    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def compute_all_text_metrics(
    prediction: str, reference: str
) -> Dict[str, float]:
    return {
        "exact_match": exact_match_score(prediction, reference),
        "f1": token_f1_score(prediction, reference),
        "rouge_l": rouge_l_f1(prediction, reference),
    }