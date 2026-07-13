import os
import hashlib
# from langchain_core.documents import DocumentLoader
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from utils.logger_handler import logger 


def get_file_md5_hex(file_path: str):    #获取文件的MD5的十六进制字符串
    if not os.path.exists(file_path):
        logger.error(f"[md5计算]文件：{file_path}不存在")
        return 
    if not os.path.isfile(file_path):
        logger.error(f"[md5计算]路径：{file_path}错误")
        return 
    md5_obj=hashlib.md5()
    chunk_size=4096  # 4KB 读取文件,避免内存溢出
    try:
        with open(file_path,"rb")as f:#"rb" 二进制读取
            while chunk:= f.read(chunk_size):
                md5_obj.update(chunk)#当chunk为空时,循环结束
                md5_hex=md5_obj.hexdigest()#生成md5的十六进制字符串
                return md5_hex
    except Exception as e:
        logger.error(f"[md5计算]文件：{file_path}计算MD5失败：{str(e)}")
        return None


def listdir_with_allowed_type(path:str,allow_types:tuple[str]):  #返回文件夹内的文件列表（允许的文件类型：pdf、txt）
    files=[]
    if not os.path.isdir(path):
        logger.error(f"[listdir_with_allowed_type]{path}不是文件夹")
        return allow_types
    for f in os.listdir(path):
        if f.endswith(allow_types):
            files.append(os.path.join(path,f))
    return tuple(files)
        



def pdf_loader(file_path: str,password=None)->list[Document]:
    return PyPDFLoader(file_path,password).load()

def txt_loader(file_path: str)->list[Document]:
    return TextLoader(file_path,encoding="utf-8").load()
