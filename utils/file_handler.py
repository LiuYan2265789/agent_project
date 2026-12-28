from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_document(path, source_name):
    """PDF 保留实际页码；纯文本不虚构页码。"""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError("暂不支持加密 PDF，请先解密后上传。")
        documents = [
            Document(page_content=page.extract_text() or "", metadata={"source": source_name, "page": index + 1})
            for index, page in enumerate(reader.pages)
        ]
    else:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("TXT / Markdown 请使用 UTF-8 编码。") from exc
        documents = [Document(page_content=text, metadata={"source": source_name})]
    return [doc for doc in documents if doc.page_content.strip()]
