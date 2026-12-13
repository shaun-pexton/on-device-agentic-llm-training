"""Score a target continuation using the per-token log-probabilities returned by vLLM.

Kept free of vLLM imports so it can be tested on its own. The input is what vLLM 0.11.0 returns in
`RequestOutput.prompt_logprobs`: one entry per prompt position (None for the first), each a dict from
token id to an object with `.logprob` and `.rank`, which always includes the token actually at that
position.
"""
from __future__ import annotations


def target_logprobs(prompt_logprobs, token_ids: list[int], n_target: int) -> dict:
    """Score the last `n_target` tokens of `token_ids`.

    Returns {"logprob": mean log-probability per target token,
             "match": True if every target token was the model's top choice, i.e. greedy decoding
                      from the prompt would have produced exactly the target}.
    """
    if n_target < 1 or n_target >= len(token_ids):
        raise ValueError("the target must be non-empty and preceded by a prompt")
    if prompt_logprobs is None or len(prompt_logprobs) != len(token_ids):
        raise ValueError("vLLM did not return one log-probability entry per prompt token")
    total, match = 0.0, True
    for pos in range(len(token_ids) - n_target, len(token_ids)):
        entry = prompt_logprobs[pos][token_ids[pos]]
        total += entry.logprob
        match = match and entry.rank == 1
    return {"logprob": total / n_target, "match": match}
