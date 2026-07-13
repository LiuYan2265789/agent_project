from datetime import datetime
import logging
import os
from utils.path_tool import get_abs_path
#日志保存的根目录
LOG_ROOT=get_abs_path('logs')

#确认日志目录存在
os.makedirs(LOG_ROOT,exist_ok=True)
#日志格式配置
DEFAULT_LOG_FORMART=logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s -%(filename)s:%(lineno)d - %(message)s'
)#asctime:日志创建的时间戳,name:日志记录器名称,levelname:日志级别,filename:文件名,lineno:文件的行号,message:日志消息

def get_logger(
    name:str="agent",
    console_level:int=logging.INFO,#控制台日志级别：控制台输出的最低级别。只有 ≥ INFO 的日志才打印到终端
    file_level:int=logging.DEBUG,#文件日志级别：文件输出的最低级别。所有 ≥ DEBUG 的日志都写入文件，保留完整调试信息
    log_file:str=None,
)->logging.Logger:
    logger=logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    #避免重复添加Handler
    if logger.handlers:
        return logger
    #创建控制台Handler
    console_handler=logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMART)
    logger.addHandler(console_handler)
    #创建文件Handler
    if not log_file:
        log_file=os.path.join(LOG_ROOT,f"{name}_{datetime.now().strftime('%Y%m%d')}.log")
    file_handler=logging.FileHandler(log_file,encoding='utf-8')
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMART)
    logger.addHandler(file_handler)

    return logger

#快捷获取日志管理器
logger=get_logger()

if __name__ == '__main__':
    logger.info('这是一条INFO日志')
    logger.debug('这是一条DEBUG日志')
    logger.error('这是一条ERROR日志')
    logger.critical('这是一条CRITICAL日志')
    logger.warning('这是一条WARNING日志')