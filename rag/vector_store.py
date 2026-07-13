import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_chroma import Chroma
from utils.config_handler import chroma_config,rag_config
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from langchain_core.documents import Document
from utils.path_tool import get_abs_path
from utils.logger_handler import logger
from utils.file_handler import pdf_loader,txt_loader,listdir_with_allowed_type,get_file_md5_hex
class VectorStore:
    def __init__(self) :
        self.vector_store=Chroma(
            collection_name=chroma_config["collection_name"],
            embedding_function=embed_model,
            persist_directory=get_abs_path(chroma_config["persist_directory"]),
        )
        self.spliter=RecursiveCharacterTextSplitter(
            chunk_size=chroma_config["chunk_size"],
            chunk_overlap=chroma_config["chunk_overlap"],
            separators=chroma_config["separator"],
            length_function=len,
        )
    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_config["k"]},)
    def load_documents(self):
        """
        从数据文件夹内读取数据文件，转为向量存入向量数据库
        要计算文件的MD5做去重
        ：return:None
        """
        md5_hex_store=get_abs_path(chroma_config["md5_hex_store"])
        def check_md5_hex(md5_for_check:str):
            if not os.path.exists(md5_hex_store):
                #创建文件
                open(md5_hex_store,"w",encoding="utf-8").close()
                return False#md5没处理过
            with open(md5_hex_store,"r",encoding="utf-8") as f:
                for line in f.readlines():
                    line=line.strip()
                    if line==md5_for_check:
                        return True#md5已处理过
                return False#md5未处理过
        def save_md5_hex(md5_for_check:str):
            with open(md5_hex_store,"a",encoding="utf-8") as f:
                f.write(md5_for_check+"\n")
        def get_file_documents(read_path:str):
            if read_path.endswith("txt"):
                return txt_loader(read_path)

            if read_path.endswith("pdf"):
                return pdf_loader(read_path)
            return []
        allowed_files_path:list[str]=listdir_with_allowed_type(
            get_abs_path(chroma_config["data_path"]),
            tuple(chroma_config["allow_knowledge_file_type"]),
            )
        for path in allowed_files_path:
            md5_hex=get_file_md5_hex(path)
            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容已经存在知识库内，跳过")
                continue
            try:
                documents:list[Document]=get_file_documents(path)
                if not documents:
                    logger.warning(f"[加载知识库]{path}内容为空，跳过")
                    continue
                split_document:list[Document]=self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后无有效文本内容，跳过")
                    continue
                self.vector_store.add_documents(split_document)
                save_md5_hex(md5_hex)
                logger.info(f"[加载知识库]{path}内容已加载到知识库内")
            except Exception as e:
                logger.error(f"[加载知识库]{path}加载失败，错误信息：{str(e)}",exc_info=True)#exc_info=True 记录详细错误信息堆栈信息，若为False，则仅记录错误信息
                continue
if __name__ == '__main__':
    vs=VectorStore()
    vs.load_documents()
    retriever=vs.get_retriever()
    results=retriever.invoke("你好")
    for result in results:
        print(result.page_content)
        print("="*20)
