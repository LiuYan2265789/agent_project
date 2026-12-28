import hashlib
import json
import os
from pathlib import Path
from threading import RLock

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import get_embedding_model
from utils.config_handler import chroma_config
from utils.file_handler import load_document
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


_document_lock = RLock()


class VectorStore:
    """单进程个人文档库：原文、版本清单、向量索引独立于原项目。"""

    def __init__(self, root=None, embeddings=None):
        self.root = Path(root or get_abs_path(""))
        self.upload_dir = self.root / chroma_config["data_path"]
        self.manifest_path = self.root / chroma_config["manifest_path"]
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._embeddings = embeddings
        self._store = None
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_config["chunk_size"],
            chunk_overlap=chroma_config["chunk_overlap"],
            separators=chroma_config["separators"],
        )

    @property
    def store(self):
        if self._store is None:
            self._store = Chroma(
                collection_name=chroma_config["collection_name"],
                embedding_function=self._embeddings or get_embedding_model(),
                persist_directory=str(self.root / chroma_config["persist_directory"]),
            )
        return self._store

    def _manifest(self):
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _save_manifest(self, manifest):
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self.manifest_path)

    def list_documents(self):
        with _document_lock:
            return sorted(self._manifest().values(), key=lambda item: item["name"])

    def ingest(self, filename, content):
        # 不使用上传路径写文件，避免路径穿越；同名文件视为版本更新。
        filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(filename).suffix.lower()
        if suffix not in (".pdf", ".txt", ".md"):
            raise ValueError("仅支持 PDF、TXT 和 Markdown 文件。")
        if not content or len(content) > 20 * 1024 * 1024:
            raise ValueError("文件不能为空，且单文件不能超过 20 MB。")
        document_id = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:24]
        version = hashlib.sha256(content).hexdigest()
        with _document_lock:
            manifest = self._manifest()
            previous = manifest.get(document_id)
            if previous and previous["version"] == version:
                return {**previous, "status": "unchanged"}
            path = self.upload_dir / f"{document_id}_{version}{suffix}"
            path.write_bytes(content)
            ids = []
            try:
                documents = load_document(path, filename)
                chunks = self.splitter.split_documents(documents)
                if not chunks:
                    raise ValueError("没有提取到可索引文本。扫描版 PDF 需要先进行 OCR。")
                ids = [f"{document_id}:{version}:{index}" for index in range(len(chunks))]
                for index, chunk in enumerate(chunks):
                    chunk.metadata.update(document_id=document_id, version=version, chunk_id=ids[index])
                # 新索引写入成功后才切换清单；旧版本仍可用于失败回退。
                for start in range(0, len(chunks), 100):
                    self.store.add_documents(chunks[start:start + 100], ids=ids[start:start + 100])
                record = {
                    "document_id": document_id, "name": filename, "version": version,
                    "path": str(path.relative_to(self.root)), "chunk_ids": ids,
                    "chunks": len(chunks), "bytes": len(content),
                }
                manifest[document_id] = record
                self._save_manifest(manifest)
            except Exception:
                if ids and self._store is not None:
                    try:
                        self.store.delete(ids=ids)
                    except Exception:
                        logger.warning("导入失败后的部分索引清理未完成，该版本不会参与检索。")
                path.unlink(missing_ok=True)
                raise
            if previous:
                try:
                    self.store.delete(ids=previous["chunk_ids"])
                    (self.root / previous["path"]).unlink(missing_ok=True)
                except Exception:
                    # 检索始终过滤清单中的当前版本，旧索引不会出现在答案中。
                    logger.warning("文档更新成功，但旧版本物理清理未完成。")
            return {**record, "status": "updated" if previous else "added"}

    def delete_document(self, document_id):
        with _document_lock:
            manifest = self._manifest()
            record = manifest.get(document_id)
            if record is None:
                raise ValueError("文档不存在，请刷新列表。")
            # 一并清理更新失败或清理中断留下的同文档旧版本。
            self.store.delete(where={"document_id": document_id})
            for path in self.upload_dir.glob(f"{document_id}_*"):
                path.unlink()
            del manifest[document_id]
            self._save_manifest(manifest)

    def search(self, query, document_ids):
        with _document_lock:
            records = [item for item in self.list_documents() if item["document_id"] in document_ids]
            if not records:
                return []
            filters = [
                {"$and": [{"document_id": {"$eq": item["document_id"]}}, {"version": {"$eq": item["version"]}}]}
                for item in records
            ]
            scope = filters[0] if len(filters) == 1 else {"$or": filters}
            return self.store.similarity_search(query, k=chroma_config["k"], filter=scope)

    def read_document(self, document_id, document_ids):
        with _document_lock:
            if document_id not in document_ids:
                raise ValueError("该文档不在当前选择范围内。")
            record = self._manifest().get(document_id)
            if record is None:
                raise ValueError("文档已更新或删除，请重新选择。")
            documents = load_document(self.root / record["path"], record["name"])
            if sum(len(doc.page_content) for doc in documents) > 30000:
                raise ValueError("全文超过初版 30000 字符上限，请使用具体问题检索，或拆分文档后总结。")
            for index, doc in enumerate(documents):
                doc.metadata["chunk_id"] = f"{document_id}:{record['version']}:full:{index}"
            return documents
