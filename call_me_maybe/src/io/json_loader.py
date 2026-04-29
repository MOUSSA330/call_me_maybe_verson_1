import json
from typing import Any


def load_json_file(file_path: str) -> Any:
    try:
        with open(file_path, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: file not found at path {file_path}")
        raise SystemExit(1)
    except json.JSONDecodeError:
        print(f"Error: invalid JSON format in path {file_path}")
        raise SystemExit(1)
