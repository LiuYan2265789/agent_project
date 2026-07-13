import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.middleware import monitor_tool,log_before_moddle,report_prompt_switch
from agent.tools import rag_summarize,get_weather,get_user_id,get_current_month,get_user_city,fetch_external_data,fill_context_for_report
from utils.prompt_loader import loader_system_prompt
from langchain.agents import create_agent
from model.factory import chat_model

class ReactAgent:
    def __init__(self):
        self.agent=create_agent(
            model=chat_model,
            system_prompt=loader_system_prompt(),
            tools=[rag_summarize,get_weather,get_user_id,get_current_month,get_user_city,fetch_external_data,fill_context_for_report],
            middleware=[monitor_tool,log_before_moddle,report_prompt_switch],
        )
    
    def execute_stream(self,query:str):#流式执行
        input_dict={
            "messages":[
                {"role":"user","content":query},
            ]
        }
        #第三个参数：context，就是上下文runtime中的信息，用于传递上下文信息，就是我们做提示词切换的标记
        for chunk in self.agent.stream(input_dict,stream_mode="values",context={"report":False}):
            latest_message=chunk["messages"][-1]
            if latest_message.content:
                yield latest_message.content.strip()+"\n"

if __name__=="__main__":
    agent=ReactAgent()
    for chunk in agent.execute_stream("给我生成我的使用报告"):
        print(chunk,end="",flush=True)