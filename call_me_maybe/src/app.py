from .cli.arguments import parse_arguments
from .io.json_loader import load_json_file
from .validation.schema_validation import validate_prompts, validate_functions
from .decoding.token_utils import convert_vocab_to_id_to_token
from .decoding.fsm_generator import generate_output_with_fsm
from .output.json_cleaner import safe_load_generated_json

import json

from llm_sdk import Small_LLM_Model
from prompt_builder import build_prompt


def main() -> int:
    args = parse_arguments()

    prompts_data = load_json_file(args.input)
    functions_data = load_json_file(args.functions_definition)
    ouput_file = args.output

    validated_prompts = validate_prompts(prompts_data)
    validated_functions = validate_functions(functions_data)

    allowed_function_names = [fn.name for fn in validated_functions]

    model = Small_LLM_Model()

    vocab_path = model.get_path_to_vocab_file()
    try:
        with open(vocab_path, "r") as f:
            vocab = json.load(f)
    except FileNotFoundError as e:
        print(e)
        raise SystemExit(1)

    id_to_token = convert_vocab_to_id_to_token(vocab)
    lst = []

    for prompt_obj in validated_prompts:
        prompt_text = build_prompt(prompt_obj, validated_functions)

        try:
            result = generate_output_with_fsm(
                model=model,
                prompt_text=prompt_text,
                original_user_request=prompt_obj.prompt,
                allowed_function_names=allowed_function_names,
                id_to_token=id_to_token,
                validated_functions=validated_functions,
                vocab=vocab,
            )
            print(result)
            lst.append(result)
        except Exception as e:
            print(f"Error while generating function name: {e}")

    final = []
    prompts = []

    for a in validated_prompts:
        prompts.append(a.prompt)

    for prompt, item in zip(prompts, lst):
        obj = safe_load_generated_json(item)

        fn_name = obj["name"]
        params = obj["parameters"]

        matched_function = None
        for fn in validated_functions:
            if fn.name == fn_name:
                matched_function = fn
                break

        if matched_function is not None:
            for param_name, param_def in matched_function.parameters.items():
                if param_name in params and param_def["type"] == "number":
                    params[param_name] = float(params[param_name])

        final.append({
            "prompt": prompt,
            "name": fn_name,
            "parameters": params
        })

    try:
        with open(ouput_file, "w", encoding="utf-8") as f:
            json.dump(final, f, indent=4, ensure_ascii=False)
            return 0
    except Exception as e:
        print(e)
        return 1
