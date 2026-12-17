from functools import lru_cache

import numpy as np

MODELS = (
    ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
)
REVISION = "+".join(revision for _, revision in MODELS)
WINDOW = 1023
THREADS = 4
STATS = ("logprob", "rank", "entropy", "variance", "chat_logprob", "cross_entropy")


@lru_cache(maxsize=1)
def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(THREADS)
    name, revision = MODELS[0]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    base, chat = (
        AutoModelForCausalLM.from_pretrained(n, revision=r, dtype=torch.float32).eval()
        for n, r in MODELS
    )
    return tokenizer, base, chat


def token_stats(text: str) -> tuple[np.ndarray, np.ndarray]:
    import torch

    tokenizer, base, chat = load()
    encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False, verbose=False)
    ids = encoded["input_ids"]
    rows = []
    for start in range(0, len(ids), WINDOW):
        target = torch.tensor(ids[start : start + WINDOW])
        inputs = torch.cat([torch.tensor([tokenizer.eos_token_id]), target[:-1]])
        with torch.inference_mode():
            logits, chat_logits = (m(inputs[None], use_cache=False).logits[0] for m in (base, chat))
            for first in range(0, len(target), 128):
                part = logits[first : first + 128]
                chosen = target[first : first + 128, None]
                logp = part.log_softmax(-1)
                prob = logp.exp()
                chat_logp = chat_logits[first : first + 128].log_softmax(-1)
                logprob = logp.gather(1, chosen)[:, 0]
                rank = (part > part.gather(1, chosen)).sum(-1)
                entropy = -(prob * logp).sum(-1)
                variance = ((prob * logp.square()).sum(-1) - entropy.square()).clamp_min(0)
                chat_logprob = chat_logp.gather(1, chosen)[:, 0]
                cross = -(chat_logp.exp() * logp).sum(-1)
                columns = [logprob, rank.float(), entropy, variance, chat_logprob, cross]
                rows.append(torch.stack(columns, 1).numpy())
    stats = np.concatenate(rows) if rows else np.zeros((0, len(STATS)), np.float32)
    offsets = np.array(encoded["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    return stats, offsets
