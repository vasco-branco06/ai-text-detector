import numpy as np

FEATURES = (
    "logprob",
    "logprob_sq",
    "log_rank",
    "log_rank_sq",
    "rank_top1",
    "rank_top10",
    "rank_over100",
    "rank_over1000",
    "entropy",
    "entropy_sq",
    "excess_surprise",
    "excess_surprise_sq",
    "scaled_surprise",
    "logprob_std",
    "log_rank_std",
    "entropy_std",
    "discrepancy",
    "perplexity_ratio",
    "chat_perplexity_ratio",
    "chat_gain",
    "chat_gain_std",
    "chat_preferred",
    "cross_entropy",
)


def spread(values: np.ndarray) -> np.ndarray:
    deviation = (values - values.mean()) ** 2
    std = np.sqrt(deviation.mean())
    return deviation / std if std > 0 else deviation


def per_token(stats: np.ndarray) -> np.ndarray:
    logprob, rank, entropy, variance, chat_logprob, cross = stats.astype(np.float64).T
    gain = chat_logprob - logprob
    log_rank = np.log1p(rank)
    excess = logprob + entropy
    return np.column_stack(
        [
            logprob,
            logprob**2,
            log_rank,
            log_rank**2,
            rank == 0,
            rank < 10,
            rank >= 100,
            rank >= 1000,
            entropy,
            entropy**2,
            excess,
            excess**2,
            excess / np.sqrt(variance + 1.0),
            spread(logprob),
            spread(log_rank),
            spread(entropy),
            excess / np.sqrt(variance.mean() + 1e-9),
            -logprob / cross.mean(),
            -chat_logprob / cross.mean(),
            gain,
            spread(gain),
            gain > 0,
            cross,
        ]
    )
