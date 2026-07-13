"""
总结服务类：用户提问，搜索参考资料，将提问和参考资料交给模型，让模型回复
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.output_parsers import StrOutputParser

from rag.vector_store import VectorStore
from utils.prompt_loader import loader_rag_prompt
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model

def print_prompt(prompt):
    print("="*20)
    print(prompt.to_string())
    print("="*20)
    return prompt


class RagSummarizeService:
    def __init__(self):
        self.vector_store=VectorStore()#向量数据库
        self.retrieve=self.vector_store.get_retriever()#检索器
        self.prompt_text=loader_rag_prompt()#加载提示词
        self.prompt_template=PromptTemplate.from_template(self.prompt_text)#组装提示词
        self.model=chat_model#模型
        self.chain=self.__init_chain__()#链

    def __init_chain__(self):
        chain=self.prompt_template|print_prompt|self.model | StrOutputParser()
        return chain
    
    def retrieve_docs(self,query:str):#检索文档的函数
        return self.retrieve.invoke(query)
    
    def rag_summarize(self,query:str)->str:#总结函数
        context_docs=self.retrieve_docs(query)
        context=""
        counter=0
        for doc in context_docs:
            counter+=1
            context+=f"[参考资料{counter}]:参考资料：{doc.page_content} | 参考元数据：{doc.metadata}\n"

        return self.chain.invoke(
            {
            "input":query,
            "context":context,
            }
        )


