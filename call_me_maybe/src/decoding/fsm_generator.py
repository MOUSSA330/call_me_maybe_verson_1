from .token_utils import append_forced_text, mask_invalid_logits
from .number_generation import extract_number_candidates, generate_number_value
from .string_generation import build_string_allowed_token_ids
from .string_generation import generate_string_value
from .function_name_generation import (
    get_valid_function_name_token_ids,
    is_complete_function_name,
)
from typing import List


def generate_output_with_fsm(
    model,
    prompt_text,
    original_user_request,
    allowed_function_names,
    id_to_token,
    validated_functions,
    vocab,
) -> str:
    input_ids = model.encode(prompt_text)[0].tolist()  # bach f kola mra nsift
    # l model prompt encode + token li 3tani add f lkher dailha
    llm_output: List[int] = []  # hada hio li kanjme3 fih ouput ids bach ndir
    # lih encode ou hio likandir lih return

    state = "START"
    current_function_text = ""  # dartha bach na3ref fin waslat l
    # fucntion ou nhet valid name

    selected_function = None
    param_keys: List[str] = []
    param_index = 0
    current_param_type = ""

    while True:
        if state == "START":
            append_forced_text(model, input_ids, llm_output, '{"name": "')
            state = "FUNCTION_NAME"

        elif state == "FUNCTION_NAME":
            logits = model.get_logits_from_input_ids(input_ids)
            # kankhatro ghir logits li ila darnahom f lawel dail function
            # ghadi ykhadmo.
            valid_token_ids = get_valid_function_name_token_ids(
                current_function_text=current_function_text,
                allowed_function_names=allowed_function_names,
                id_to_token=id_to_token,
            )
            # valid_token_ids = []
            if not valid_token_ids:
                raise ValueError(
                    f"No valid token ids found for function name from "
                    f"{current_function_text}"
                )

            masked_logits = mask_invalid_logits(logits, valid_token_ids)
            next_token_id = masked_logits.index(max(masked_logits))
            next_token_str = id_to_token[next_token_id]

            print(f"token ->>{next_token_str}")

            input_ids.append(next_token_id)
            llm_output.append(next_token_id)
            current_function_text += next_token_str

            if is_complete_function_name(
                current_function_text,
                allowed_function_names
            ):

                # ---------------------------------------------------------
                for fn in validated_functions:
                    if fn.name == current_function_text:
                        selected_function = fn
                        break

                if selected_function is None:
                    raise ValueError("Selected function not found.")
                param_keys = list(selected_function.parameters.keys())
                param_index = 0

                append_forced_text(model, input_ids, llm_output, '"')
                state = "AFTER_NAME"

        elif state == "AFTER_NAME":
            append_forced_text(model, input_ids, llm_output, ',')
            state = "PARAMETERS_KEY"
            continue

        elif state == "PARAMETERS_KEY":
            append_forced_text(model, input_ids, llm_output, '"parameters"')
            state = "PARAMETERS_COLON"
            continue

        elif state == "PARAMETERS_COLON":
            append_forced_text(model, input_ids, llm_output, ': {')
            state = "PARAM_KEY"
            continue

        elif state == "PARAM_KEY":
            if param_index >= len(param_keys):
                state = "END_PARAMETERS"
                continue

            param_name = param_keys[param_index]
            append_forced_text(model, input_ids,
                               llm_output, f'"{param_name}": ')
            current_param_type = (
                selected_function.parameters[param_name]["type"])
            state = "PARAM_VALUE"
            continue
    # -----------------------
    # ------------------------
        elif state == "PARAM_VALUE":
            if current_param_type in ("number", "integer"):
                number_candidates = extract_number_candidates(
                    original_user_request)

                if param_index < len(number_candidates):
                    chosen_candidates = [number_candidates[param_index]]
                else:
                    chosen_candidates = number_candidates

                generate_number_value(
                    model=model,
                    input_ids=input_ids,
                    llm_output=llm_output,
                    id_to_token=id_to_token,
                    number_candidates=chosen_candidates,
                )

            elif current_param_type == "string":
                string_allowed_ids = build_string_allowed_token_ids(
                    model=model,
                    prompt_text=prompt_text,
                    input_ids=input_ids,
                    vocab=vocab,
                )
                generate_string_value(
                    model=model,
                    input_ids=input_ids,
                    llm_output=llm_output,
                    id_to_token=id_to_token,
                    string_allowed_ids=string_allowed_ids,
                )

            else:
                append_forced_text(model, input_ids, llm_output, 'null')

            param_index += 1

            if param_index < len(param_keys):
                append_forced_text(model, input_ids, llm_output, ', ')
                state = "PARAM_KEY"
            else:
                state = "END_PARAMETERS"
            continue
        elif state == "END_PARAMETERS":
            append_forced_text(model, input_ids, llm_output, '}}')
            break
# ------------------------------
    return model.decode(llm_output)
