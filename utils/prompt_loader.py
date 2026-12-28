from pathlib import Path

from utils.config_handler import prompt_config
from utils.path_tool import get_abs_path


def loader_system_prompt():
    return Path(get_abs_path(prompt_config["main_prompt_path"])).read_text(encoding="utf-8")
