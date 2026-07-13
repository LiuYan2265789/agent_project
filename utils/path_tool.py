"""
为整个工程提供统一的绝对路径
"""
import os
def get_project_root() -> str:
    """
    获取工程根目录
    返回字符串格式的工程根目录
    """
    #获取当前文件的绝对路径
    current_file=os.path.abspath(__file__)
    #获取当前文件所在目录的绝对路径
    current_dir=os.path.dirname(current_file)
    #获取工程根目录的绝对路径
    project_root=os.path.dirname(current_dir)
    return project_root
   
def get_abs_path(relative_path: str) -> str:
    """
    传入相对路径得到绝对路径
    """
    project_root=get_project_root()
    return os.path.join(project_root,relative_path)



    