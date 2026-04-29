from typing import Dict, List


def get_valid_function_name_token_ids(
    current_function_text: str,
    allowed_function_names: List[str],
    id_to_token: Dict[int, str],
) -> List[int]:
    valid_ids: List[int] = []

    for token_id, token_str in id_to_token.items():
        candidate = current_function_text + token_str

        for fn_name in allowed_function_names:
            if fn_name.startswith(candidate):
                valid_ids.append(token_id)
                break

    return valid_ids


def is_complete_function_name(
    current_function_text: str,
    allowed_function_names: List[str]
) -> bool:
    return current_function_text in allowed_function_names
