"""Multi-perspective caption evaluation metrics: BLEU-1..4, CIDEr-D, ROUGE-L, Distinct, CLIPScore."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from PIL import Image
from tqdm import tqdm

_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")


def tokenize_caption(text: str) -> list[str]:
    """Lowercase, strip punctuation, and whitespace-tokenize (COCO/PTB-style evaluation)."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    return cleaned.split() if cleaned else []


def compute_bleu_scores(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
) -> dict[str, float]:
    """Compute corpus-level BLEU-1 through BLEU-4 (returned on 0-1 scale)."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have identical length")
    if not predictions:
        return {"BLEU-1": 0.0, "BLEU-2": 0.0, "BLEU-3": 0.0, "BLEU-4": 0.0}

    hypotheses = [tokenize_caption(p) for p in predictions]
    refs_tok = [[tokenize_caption(r) for r in ref_list] for ref_list in references]
    smooth = SmoothingFunction().method1

    weights = {
        "BLEU-1": (1.0, 0.0, 0.0, 0.0),
        "BLEU-2": (0.5, 0.5, 0.0, 0.0),
        "BLEU-3": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
        "BLEU-4": (0.25, 0.25, 0.25, 0.25),
    }
    return {
        name: round(float(corpus_bleu(refs_tok, hypotheses, weights=w, smoothing_function=smooth)), 4)
        for name, w in weights.items()
    }


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    """Return multiset Counter of n-grams of order n."""
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_cider_d(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    n_max: int = 4,
    sigma: float = 6.0,
) -> float:
    """Compute corpus-level CIDEr-D (Vedantam et al., 2015).

    Pure-Python/NumPy implementation matching the standard COCO/pycocoevalcap CIDEr-D
    formulation: TF-IDF weighted n-gram cosine similarity with Gaussian length penalty
    scaled by 10.0.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have identical length")
    num_images = len(predictions)
    if num_images == 0:
        return 0.0

    # Document frequency across images for each n-gram order (matching reference implementation)
    doc_freqs: list[defaultdict[tuple[str, ...], int]] = [
        defaultdict(int) for _ in range(n_max)
    ]
    ref_counts_per_img: list[list[list[Counter[tuple[str, ...]]]]] = []
    hyp_counts_per_img: list[list[Counter[tuple[str, ...]]]] = []
    ref_lens_per_img: list[list[int]] = []
    hyp_lens_per_img: list[int] = []

    for pred, ref_list in zip(predictions, references):
        h_tok = tokenize_caption(pred)
        hyp_lens_per_img.append(len(h_tok))
        hyp_counts_per_img.append([_ngrams(h_tok, n) for n in range(1, n_max + 1)])

        seen_ngrams: list[set[tuple[str, ...]]] = [set() for _ in range(n_max)]
        img_ref_counts: list[list[Counter[tuple[str, ...]]]] = []
        img_ref_lens: list[int] = []
        for ref in ref_list:
            r_tok = tokenize_caption(ref)
            img_ref_lens.append(len(r_tok))
            r_ng = [_ngrams(r_tok, n) for n in range(1, n_max + 1)]
            img_ref_counts.append(r_ng)
            for k in range(n_max):
                seen_ngrams[k].update(r_ng[k].keys())

        for k in range(n_max):
            for gram in seen_ngrams[k]:
                doc_freqs[k][gram] += 1

        ref_counts_per_img.append(img_ref_counts)
        ref_lens_per_img.append(img_ref_lens)

    ref_log_n = math.log(max(1.0, float(num_images)))

    def _tfidf_vec(
        counts: Counter[tuple[str, ...]], df: defaultdict[tuple[str, ...], int]
    ) -> tuple[dict[tuple[str, ...], float], float]:
        total = float(sum(counts.values()))
        if total == 0.0:
            return {}, 0.0
        vec: dict[tuple[str, ...], float] = {}
        norm_sq = 0.0
        for gram, c in counts.items():
            # Classic CIDEr-D IDF: log(max(1, N) / max(1, df))
            idf = ref_log_n - math.log(max(1.0, float(df.get(gram, 0))))
            val = (float(c) / total) * max(0.0, idf)
            vec[gram] = val
            norm_sq += val * val
        return vec, math.sqrt(norm_sq)

    img_scores: list[float] = []
    for idx in range(num_images):
        h_len = hyp_lens_per_img[idx]
        refs_for_img = ref_counts_per_img[idx]
        n_refs = len(refs_for_img)
        if n_refs == 0:
            img_scores.append(0.0)
            continue

        ngram_scores: list[float] = []
        for k in range(n_max):
            h_vec, h_norm = _tfidf_vec(hyp_counts_per_img[idx][k], doc_freqs[k])
            if h_norm == 0.0:
                ngram_scores.append(0.0)
                continue

            score_k = 0.0
            for r_idx in range(n_refs):
                r_vec, r_norm = _tfidf_vec(refs_for_img[r_idx][k], doc_freqs[k])
                if r_norm == 0.0:
                    continue
                # CIDEr-D clips hypothesis TF-IDF to reference TF-IDF
                dot = 0.0
                for gram, h_val in h_vec.items():
                    if gram in r_vec:
                        dot += min(h_val, r_vec[gram]) * r_vec[gram]
                delta = float(h_len - ref_lens_per_img[idx][r_idx])
                length_penalty = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
                score_k += (dot / (h_norm * r_norm)) * length_penalty

            ngram_scores.append((score_k / float(n_refs)) * 10.0)

        img_scores.append(float(np.mean(ngram_scores)))

    return round(float(np.mean(img_scores)), 4)


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Compute Longest Common Subsequence length between two token lists."""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [0] * (n + 1)
    for tok_a in a:
        prev = 0
        for j, tok_b in enumerate(b, start=1):
            temp = dp[j]
            if tok_a == tok_b:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def compute_rouge_l(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    beta: float = 1.2,
) -> float:
    """Compute corpus-mean COCO-style ROUGE-L F-beta score."""
    if not predictions:
        return 0.0
    beta_sq = beta * beta
    scores: list[float] = []
    for pred, ref_list in zip(predictions, references):
        p_tok = tokenize_caption(pred)
        if not p_tok or not ref_list:
            scores.append(0.0)
            continue
        best = 0.0
        for ref in ref_list:
            r_tok = tokenize_caption(ref)
            if not r_tok:
                continue
            lcs = _lcs_length(p_tok, r_tok)
            if lcs == 0:
                continue
            prec = lcs / len(p_tok)
            rec = lcs / len(r_tok)
            f_val = ((1.0 + beta_sq) * prec * rec) / (rec + beta_sq * prec)
            best = max(best, f_val)
        scores.append(best)
    return round(float(np.mean(scores)), 4)


def compute_diversity_stats(predictions: Sequence[str]) -> dict[str, float]:
    """Compute average caption length, vocabulary size, Distinct-1, and Distinct-2."""
    all_unigrams: list[str] = []
    all_bigrams: list[tuple[str, str]] = []
    lengths: list[int] = []
    for pred in predictions:
        toks = tokenize_caption(pred)
        lengths.append(len(toks))
        all_unigrams.extend(toks)
        all_bigrams.extend(zip(toks[:-1], toks[1:]))

    distinct_1 = len(set(all_unigrams)) / len(all_unigrams) if all_unigrams else 0.0
    distinct_2 = len(set(all_bigrams)) / len(all_bigrams) if all_bigrams else 0.0
    return {
        "Avg_Len": round(float(np.mean(lengths)) if lengths else 0.0, 2),
        "Vocab_Size": float(len(set(all_unigrams))),
        "Distinct-1": round(distinct_1, 4),
        "Distinct-2": round(distinct_2, 4),
    }


class CLIPScoreEvaluator:
    """Reference-free CLIPScore evaluator (Hessel et al., 2021) using ViT-B/32."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "auto",
        weight: float = 2.5,
    ) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.model_name = model_name
        self.weight = weight
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        )
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def score_pairs(
        self,
        images: Sequence[Image.Image],
        captions: Sequence[str],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> dict[str, Any]:
        """Compute per-pair and corpus CLIPScore (w * max(cos, 0)) and raw cosine similarity."""
        if len(images) != len(captions):
            raise ValueError("images and captions must have identical length")
        if not images:
            return {"CLIPScore": 0.0, "CLIP_Cosine": 0.0, "per_sample": []}

        per_sample_cos: list[float] = []
        indices = range(0, len(images), batch_size)
        iterator = tqdm(indices, desc="CLIPScore", disable=not show_progress)

        for start in iterator:
            img_batch = [img.convert("RGB") for img in images[start : start + batch_size]]
            txt_batch = list(captions[start : start + batch_size])
            inputs = self.processor(
                text=txt_batch,
                images=img_batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ):
                img_feats = self.model.get_image_features(pixel_values=inputs["pixel_values"])
                txt_feats = self.model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            cos = (img_feats * txt_feats).sum(dim=-1).float().cpu().tolist()
            per_sample_cos.extend(cos)

        per_sample_clip = [self.weight * max(c, 0.0) for c in per_sample_cos]
        return {
            "CLIPScore": round(float(np.mean(per_sample_clip)), 4),
            "CLIP_Cosine": round(float(np.mean(per_sample_cos)), 4),
            "per_sample": [round(s, 4) for s in per_sample_clip],
        }


def compute_all_text_metrics(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
) -> dict[str, float]:
    """Compute BLEU-1..4, CIDEr-D, ROUGE-L, and lexical diversity stats."""
    metrics: dict[str, float] = {}
    metrics.update(compute_bleu_scores(predictions, references))
    metrics["CIDEr"] = compute_cider_d(predictions, references)
    metrics["ROUGE-L"] = compute_rouge_l(predictions, references)
    metrics.update(compute_diversity_stats(predictions))
    return metrics
