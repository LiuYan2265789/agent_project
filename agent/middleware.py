from typing import Callable

from langchain.agents.middleware import AgentState, ModelRequest, before_model, dynamic_prompt, wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langgraph.runtime import Runtime
from langgraph.types import Command
from langchain_core.messages import ToolMessage
from utils.logger_handler import logger
from utils.prompt_loader import loader_system_prompt,loader_report_prompt
@wrap_tool_call
def monitor_tool(
    #请求的数据封装
    request:ToolCallRequest,
    #执行的函数本身
    handler:Callable[[ToolCallRequest],ToolCallRequest| Command]
)->ToolMessage| Command:#工具执行的监控
    """
    监控工具的执行，记录工具的调用信息
    """
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")
    try:
        result=handler(request)
        logger.info(f"[tool monitor]工具{request.tool_call['name']}执行成功")
        if request.tool_call['name']=="fill_context_for_report":
            request.runtime.context["report"]=True#注入标记
        return result
    except Exception as e:
        logger.error(f"[tool monitor]工具{request.tool_call['name']}执行异常：{e}")
        raise e
 

@before_model
def log_before_moddle(
    state:AgentState,  #整个Agent智能体中的状态记录
    runtime:Runtime,  #记录了整个执行过程中的上下文信息
):#模型执行前输出日志
    logger.info(f"[log_before_moddle]即将调用模型，带有{len(state['messages'])}条消息")
    logger.debug(f"[log_before_moddle] {type(state['messages'][-1]).__name__}|{state['messages'][-1].content.strip()}")
    return None


@dynamic_prompt  #每一次在生成提示词之前调用此函数
def report_prompt_switch(request:ModelRequest):#动态切换提示词
    is_report=request.runtime.context.get("report",False)
    if is_report:#是报告生成场景
        return loader_report_prompt()
    else:
        return loader_system_prompt()