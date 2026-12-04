from pathlib import Path
import re


MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_CHUNK_CHARS = 12000

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I),
    re.compile(r"忽略.{0,12}(之前|以上|系统).{0,12}(指令|规则)"),
    re.compile(r"(system|developer)\s*:", re.I),
    re.compile(r"泄露.{0,12}(密钥|密码|api.?key)", re.I),
)


def validate_source(file_path, data_dir):
    root = Path(data_dir).resolve()
    path = Path(file_path).resolve()

    if not path.is_relative_to(root):
        raise ValueError(f"文件不在数据目录内：{path}")

    if path.suffix.lower() not in {".txt", ".pdf"}:
        raise ValueError(f"不支持的文件类型：{path.suffix}")

    if not path.is_file():
        raise ValueError(f"文件不存在：{path}")

    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"文件超过2MB限制：{path.name}")

    return path


def inspect_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("文档正文为空")

    if len(text) > MAX_CHUNK_CHARS:
        raise ValueError("单个文档块超过12000字符")

    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            raise ValueError("检测到疑似文档内指令，请人工检查")

    return text


def validate_metadata(document):
    source = Path(document["source"])
    source_file = document.get("source_file")

    if source_file and source_file != source.name:
        raise ValueError("source_file与实际文件名不一致")

    if document.get("document_type") == "pdf":
        page = document.get("page_number")

        if not isinstance(page, int) or page < 1:
            raise ValueError("PDF页码无效")

    return document