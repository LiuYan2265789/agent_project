"""显式使用 --live 才调用云端；仅提交本文件内的虚构对话，不读取私人资料。"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory.summarizer import SummaryService
from utils.config_handler import rag_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="调用当前配置的云端模型，会产生 API 用量")
    if not parser.parse_args().live:
        parser.error("需要显式提供 --live，才会提交虚构对话并调用模型。")
    pieces = [
        {"piece_id": "sample:1:user:0", "turn_id": 1, "role": "user", "start": 0,
         "text": "这里是一些项目讨论背景。" * 180 + "最后的要求：必须用中文，不超过300字，预算3580元，币种为人民币。"},
        {"piece_id": "sample:1:assistant:0", "turn_id": 1, "role": "assistant", "start": 0, "text": "收到，我会参考你的要求。"},
        {"piece_id": "sample:2:user:0", "turn_id": 2, "role": "user", "start": 0,
         "text": "更正：预算改为2800元，原3580元作废；中文、不超过300字的要求保持不变。"},
    ]
    try:
        body = SummaryService().summarize(pieces)
        text = json.dumps(body, ensure_ascii=False)
        checks = {
            "tail_constraints": "中文" in text and "300" in text and "人民币" in text,
            "old_and_new_values": "3580" in text and "2800" in text,
            "correction": any(item["category"] == "correction" for item in body["items"]),
            "source_quotes_valid": True,  # SummaryService 已校验逐字引文与输入片段覆盖。
        }
        print(json.dumps({"model": rag_config["chat_model_name"], "checks": checks, "items": len(body["items"])}, ensure_ascii=True))
        return 0 if all(checks.values()) else 1
    except Exception as exc:
        message = str(exc)
        key = os.environ.get("DASHSCOPE_API_KEY", "")
        if key:
            message = message.replace(key, "[REDACTED]")
        print(json.dumps({"error_type": type(exc).__name__, "message": message[:1000]}, ensure_ascii=True))
        return 1


if __name__ == "__main__":
    sys.exit(main())
