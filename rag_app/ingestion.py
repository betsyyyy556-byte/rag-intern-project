from pathlib import Path

from rag_app.pdf_loader import load_pdf
from rag_app.security_checks import (
    inspect_text,
    validate_metadata,
    validate_source,
)


def load_documents(data_dir):
    root = Path(data_dir).resolve()
    documents = []

    for candidate in sorted(root.iterdir()):
        if not candidate.is_file():
            continue

        if candidate.suffix.lower() not in {".txt", ".pdf"}:
            continue

        path = validate_source(candidate, root)

        if path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8").strip()

            if not text:
                continue

            items = [{
                "chunk_id": path.stem,
                "text": text,
                "source": str(path),
                "source_file": path.name,
                "document_type": "text",
                "page_number": 0,
                "paragraph_index": 0,
                "position": "",
            }]
        else:
            items = load_pdf(path)["documents"]

        for item in items:
            validate_metadata(item)
            inspect_text(item["text"])
            documents.append(item)

    if not documents:
        raise ValueError("目录中没有可用的TXT或文本型PDF")

    ids = [item["chunk_id"] for item in documents]

    if len(ids) != len(set(ids)):
        raise ValueError("导入结果包含重复chunk_id")

    return documents