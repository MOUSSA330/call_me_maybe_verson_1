from typing import Dict, List
from llm_sdk import Small_LLM_Model
from .token_utils import append_forced_text, mask_invalid_logits


def extract_number_candidates(prompt_text: str) -> List[str]:
    numbers = []
    i = 0

    while i < len(prompt_text):
        current = prompt_text[i]
        # minus or digit and befor ar9em wra fasila
        if current.isdigit() or (
            current == "-"
            and i + 1 < len(prompt_text)
            and prompt_text[i + 1].isdigit()
        ):
            number = ""
            if current == "-":
                number += "-"
                i += 1
            while i < len(prompt_text) and prompt_text[i].isdigit():
                number += prompt_text[i]
                i += 1
            # after fasila
            if (
                i < len(prompt_text)
                and prompt_text[i] == "."
                and i + 1 < len(prompt_text)  # end of string
                and prompt_text[i + 1].isdigit()  # after point is digit
            ):
                number += "."
                i += 1

                while i < len(prompt_text) and prompt_text[i].isdigit():
                    number += prompt_text[i]
                    i += 1
            numbers.append(number)
        else:
            i += 1
    return numbers


def get_valid_number_token_ids(
    current_number_text: str,
    number_candidates: List[str],
    id_to_token: Dict[int, str],
) -> List[int]:
    valid_ids: List[int] = []

    for token_id, token_str in id_to_token.items():
        candidate = current_number_text + token_str

        for number in number_candidates:
            if number.startswith(candidate):
                valid_ids.append(token_id)
                break

    return valid_ids


def generate_number_value(
    model: Small_LLM_Model,
    input_ids: List[int],
    llm_output: List[int],
    id_to_token: Dict[int, str],
    number_candidates: List[str],
) -> None:
    if not number_candidates:
        append_forced_text(model, input_ids, llm_output, "0")
        return

    current_number_text = ""

    while True:
        logits = model.get_logits_from_input_ids(input_ids)
        valid_token_ids = get_valid_number_token_ids(
            current_number_text=current_number_text,
            number_candidates=number_candidates,
            id_to_token=id_to_token,  # vocab
        )

        if not valid_token_ids:
            if current_number_text:
                return
            append_forced_text(model, input_ids, llm_output, "0")
            return

        masked_logits = mask_invalid_logits(logits, valid_token_ids)
        next_token_id = masked_logits.index(max(masked_logits))
        next_token_str = id_to_token[next_token_id]

        print(f"token ->>{next_token_str}")

        input_ids.append(next_token_id)
        llm_output.append(next_token_id)
        current_number_text += next_token_str

        if current_number_text in number_candidates:  # base case
            return
