from typing import Any, List
from pydantic import ValidationError
from models import Prompt, FunctionDefinition


def validate_prompts(prompts_data: Any) -> List[Prompt]:
    try:
        if not prompts_data:
            raise ValueError("Prompt list is empty.")

        validated_prompts: List[Prompt] = []
        for prompt_item in prompts_data:
            validated_prompts.append(Prompt(**prompt_item))
        return validated_prompts

    except ValidationError as e:
        print("Invalid prompt format:")
        print(e)
        raise SystemExit(1)
    except ValueError as e:
        print(f"Error: {e}")
        raise SystemExit(1)


def validate_functions(functions_data: Any) -> List[FunctionDefinition]:
    try:
        if not functions_data:
            raise ValueError("Functions list is empty.")

        validated_functions: List[FunctionDefinition] = []
        for function_item in functions_data:
            validated_functions.append(FunctionDefinition(**function_item))

        names = [fn.name for fn in validated_functions]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate function names detected.")

        return validated_functions

    except ValidationError as e:
        print("Invalid function format:")
        print(e)
        raise SystemExit(1)
    except ValueError as e:
        print(f"Error: {e}")
        raise SystemExit(1)
