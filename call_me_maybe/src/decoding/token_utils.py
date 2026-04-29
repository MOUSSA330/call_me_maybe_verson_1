from typing import Any, Dict, List
from llm_sdk import Small_LLM_Model


def mask_invalid_logits(logits: Any,
                        valid_token_ids: List[int]) -> List[float]:
    valid_set = set(valid_token_ids)
    masked = logits.copy()

    for i in range(len(masked)):
        if i not in valid_set:
            masked[i] = float("-inf")

    return masked


def convert_vocab_to_id_to_token(raw_vocab: Dict[Any, Any]) -> Dict[int, str]:
    converted: Dict[int, str] = {}
    for token_str, token_id in raw_vocab.items():
        converted[int(token_id)] = token_str
    return converted


def append_forced_text(
    model: Small_LLM_Model,
    input_ids: List[int],
    llm_output: List[int],
    text: str
) -> None:
    tokens = model.encode(text)[0].tolist()
    input_ids.extend(tokens)
    llm_output.extend(tokens)
