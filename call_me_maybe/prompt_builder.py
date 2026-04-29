from typing import List
from models import Prompt, FunctionDefinition


def format_function_definition(function: FunctionDefinition) -> str:
    lines = [
        f"Function name: {function.name}",
        f"Description: {function.description}",
        "Parameters:"
    ]
    for p_name, p_def in function.parameters.items():
        lines.append(f"  - {p_name}: {p_def['type']}")
    lines.append(f"Return: {function.returns['type']}")
    lines.append("")
    return "\n".join(lines)


def build_prompt(user_prompt: Prompt,
                 functions: List[FunctionDefinition]) -> str:
    formatted_functions = "\n".join(
        format_function_definition(function)
        for function in functions
    )

    return (
        "You are a function selection system.\n"
        "Choose the best function for the user request.\n"
        "Extract the correct argument values.\n"
        "Be precise.\n\n"

        "Important extraction rules:\n"
        "- For number parameters, extract the exact numeric values from the user request.\n"
        "- If a numeric value is an integer, it should still be treated as a number like 2.0, 16.0, 144.0 when appropriate.\n"
        "- For string parameters, extract the exact text span from the user request.\n"
        "- For regex replacement tasks:\n"
        "  * 'all vowels' means regex = [aeiouAEIOU]\n"
        "  * 'all numbers' means regex = \\\\d+\n"
        "  * 'asterisks' means replacement = *\n"
        "  * if the request says substitute the word 'x', then regex = x\n"
        "  * if the request says replace with 'y' or with y, then replacement = y\n"
        "- Do not invent values.\n"
        "- Prefer exact substrings from the user request.\n\n"

        "Available functions:\n"
        f"{formatted_functions}\n"
        "User request:\n"
        f"{user_prompt.prompt}\n"
    )