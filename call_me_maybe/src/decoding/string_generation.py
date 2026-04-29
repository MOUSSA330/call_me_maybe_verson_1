from typing import Dict, List
from llm_sdk import Small_LLM_Model
from .token_utils import append_forced_text, mask_invalid_logits


def build_string_allowed_token_ids(
    model: Small_LLM_Model,
    prompt_text: str,
    input_ids: List[int],
    vocab: Dict[str, int],
) -> List[int]:
    allowed_ids: List[int] = []

    for token_str, token_id in vocab.items():
        if "\n" in token_str or "\t" in token_str:
            continue
        if token_str in prompt_text:
            allowed_ids.append(token_id)

    allowed_ids.extend(input_ids)

    for ch in ['"', "'", " ", "-", "_", ".", ",", "?", "!", ":", ";",
               "(", ")", "[", "]", "{", "}",
               "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
               "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
               "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
               "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
               "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]:
        allowed_ids.extend(model.encode(ch)[0].tolist())

    return list(set(allowed_ids))
# ---------------------------------------
# ------------------------------------------


def generate_string_value(
    model: Small_LLM_Model,
    input_ids: List[int],
    llm_output: List[int],
    id_to_token: Dict[int, str],
    string_allowed_ids: List[int],
) -> None:
    append_forced_text(model, input_ids, llm_output, '"')

    max_steps = 30
    steps = 0

    while steps < max_steps:
        logits = model.get_logits_from_input_ids(input_ids)
        masked_logits = mask_invalid_logits(logits, string_allowed_ids)

        next_token_id = masked_logits.index(max(masked_logits))
        next_token_str = id_to_token[next_token_id]

        print(f"token ->>{next_token_str}")

        if '"' in next_token_str:
            append_forced_text(model, input_ids, llm_output, '"')
            return

        input_ids.append(next_token_id)
        llm_output.append(next_token_id)

        steps += 1

    append_forced_text(model, input_ids, llm_output, '"')
