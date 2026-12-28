import time

from langchain.agents.middleware import before_model, wrap_tool_call

from utils.logger_handler import logger


@wrap_tool_call
def monitor_tool(request, handler):
    started = time.perf_counter()
    name = request.tool_call["name"]
    try:
        result = handler(request)
    except Exception:
        logger.warning("工具执行失败: %s", name)
        raise
    logger.info("工具=%s 耗时=%.2fs", name, time.perf_counter() - started)
    return result


@before_model
def log_before_model(state, runtime):
    # 私人文档正文、用户问题和工具参数不写入日志。
    logger.info("调用模型，消息数量=%d", len(state["messages"]))
