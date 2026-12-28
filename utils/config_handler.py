from pathlib import Path

import yaml

from utils.path_tool import get_abs_path


def load_config(name):
    return yaml.safe_load(Path(get_abs_path(f"config/{name}.yml")).read_text(encoding="utf-8"))


rag_config = load_config("rag")
chroma_config = load_config("chroma")
prompt_config = load_config("prompt")
memory_config = load_config("memory")
