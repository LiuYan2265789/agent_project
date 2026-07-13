from utils.config_handler import prompt_config
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

def loader_system_prompt():
    try:
        system_prompt_path=get_abs_path(prompt_config["main_prompt_path"])
    except KeyError as e:
        logger.error(f"[loader_system_prompt]在yaml配置文件中未找到main_prompt_path")
        raise e
    try:
        return open(system_prompt_path,"r",encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[loader_system_prompt]读取系统提示词失败：{str(e)}")
        raise e

def loader_rag_prompt():
    try:
        rag_prompt_path=get_abs_path(prompt_config["rag_summarize_prompt_path"])
    except KeyError as e:
        logger.error(f"[loader_rag_prompt]在yaml配置文件中未找到rag_summarize_prompt_path")
        raise e
    try:
        return open(rag_prompt_path,"r",encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[loader_rag_prompt]读取rag提示词失败：{str(e)}")
        raise e

def loader_report_prompt():
    try:
        report_prompt_path=get_abs_path(prompt_config["report_prompt_path"])
    except KeyError as e:
        logger.error(f"[loader_report_prompt]在yaml配置文件中未找到report_prompt_path")
        raise e
    try:
        return open(report_prompt_path,"r",encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[loader_report_prompt]读取report提示词失败：{str(e)}")
        raise e


if __name__ == '__main__':
    print(loader_report_prompt())