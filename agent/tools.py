import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
import random
import json
import urllib.request
from datetime import datetime
from utils.logger_handler import logger
from utils.config_handler import agent_config
from langchain_core.tools import tool
from utils.path_tool import get_abs_path
from rag.rag_service import RagSummarizeService 
from datetime import datetime

rag=RagSummarizeService()


external_data={}

@tool(description="从向量存储中检索参考资料")
def rag_summarize(query:str):
    return rag.rag_summarize(query)

@tool(description="获取城市的天气,以消息字符串的形式返回")
def get_weather(city:str):
    try:
        url = f"http://wttr.in/{urllib.parse.quote(city)}?format=j1"
        with urllib.request.urlopen(url, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        current = data["current_condition"][0]
        weather_desc = current["weatherDesc"][0]["value"]
        temp_c = current["temp_C"]
        humidity = current["humidity"]
        wind_speed = current["windspeedKmph"]
        return f"{city}当前天气：{weather_desc}，温度{temp_c}°C，湿度{humidity}%，风速{wind_speed}km/h"
    except Exception as e:
        logger.warning(f"[get_weather] 天气查询失败({city}): {e}")
        return f"未能获取{city}的天气信息"

@tool(description="获取用户所在地城市的名称，以纯字符串形式返回")
def get_user_city():
    try:
        with urllib.request.urlopen("http://ip-api.com/json/", timeout=5) as resp:
            data = json.loads(resp.read().decode())
            if data.get("status") == "success":
                return data["city"]
            else:
                logger.warning(f"[get_user_city] IP API 返回失败: {data}")
                return "未知城市"
    except Exception as e:
        logger.warning(f"[get_user_city] IP 地理位置查询失败: {e}")
        return "未知城市"
    
@tool(description="获取用户的ID，以纯字符串形式返回")
def get_user_id()->str:
    return random.choice(agent_config["user_id"])
    
@tool(description="获取当前月份，以纯字符串形式返回")
def get_current_month()->str:
    return str(datetime.now().month)


def generate_external_data():
    """
    {
    "user_id":{
        "month" : {"特征" ：xxx,"效率" ：xxx}
        "month" : {"特征" ：xxx,"效率" ：xxx}
        .....
    }
        {
    "user_id":{
        "month" : {"特征" ：xxx,"效率" ：xxx}
        "month" : {"特征" ：xxx,"效率" ：xxx}
        .....
    }
        {
    "user_id":{
        "month" : {"特征" ：xxx,"效率" ：xxx}
        "month" : {"特征" ：xxx,"效率" ：xxx}
        .....
    }
    """
    if not external_data:
        external_data_path=get_abs_path(agent_config["external_data_path"])
        if not os.path.exists(external_data_path):
            raise FileNotFoundError(f"外部数据文件不存在：{external_data_path}")
        with open(external_data_path,"r",encoding="utf-8") as f:
            lines=f.readlines()[1:]
            for line in lines:
                arr:list[str]=line.strip().split(",")
                user_id:str=arr[0].replace('"','')
                feature:str=arr[1].replace('"','')
                efficience:str=arr[2].replace('"','')#效率
                consumable:str=arr[3].replace('"','')#消耗品类型
                comparison:str=arr[4].replace('"','')#对比
                time:str=arr[5].replace('"','')

                if user_id not in external_data:
                    external_data[user_id]={}#判断用户ID是否是第一次添加

                external_data[user_id][time]={
                    "特征":feature,
                    "效率":efficience,
                    "消耗品类型":consumable,
                    "对比":comparison,
                }    

@tool(description="从外部系统中获取用户的使用记录，以纯字符串形式返回，若为检索到则返回空字符串")
def fetch_external_data(user_id:str,month:str)->str:
    generate_external_data()
    try:
        return external_data[user_id][month]
    except KeyError:
        logger.warning(f"[external_data]未能检索到用户{user_id}在{month}月的使用记录")
        return ""
    
@tool(description="无入参，无返回值，调后触发中间件自动为报告生成的场景动态注入上下文信息，为后续提示词切换提供上下文信息")
def fill_context_for_report():
    return "fill_context_for_report已调用"