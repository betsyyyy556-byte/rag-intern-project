import argparse
import json
from pathlib import Path

import pymupdf


HEADER_RATIO = 0.08
FOOTER_RATIO = 0.92


def clean_text(text):
    return " ".join(text.split())


def load_pdf(file_path):
    path = Path(file_path).resolve()

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            f"文件不是PDF：{path}"
        )

    if not path.exists():
        raise ValueError(
            f"PDF文件不存在：{path}"
        )

    try:
        document = pymupdf.open(path)
    except Exception as error:
        raise ValueError(
            f"无法打开PDF，文件可能已损坏：{path}"
        ) from error

    documents = []
    empty_pages = []

    try:
        if document.needs_pass:
            raise ValueError(
                f"PDF需要密码，无法解析：{path}"
            )

        page_count = document.page_count

        for page_index in range(page_count):
            page = document[page_index]
            page_number = page_index + 1
            header_limit = page.rect.height * HEADER_RATIO
            footer_limit = page.rect.height * FOOTER_RATIO

            try:
                blocks = page.get_text(
                    "blocks",
                    sort=True,
                )
            except Exception as error:
                raise ValueError(
                    f"第{page_number}页文本提取失败"
                ) from error

            paragraph_index = 0

            for block in blocks:
                if len(block) < 7:
                    continue

                x0, y0, x1, y1, raw_text = block[:5]
                block_type = block[6]

                if block_type != 0:
                    continue

                if y1 <= header_limit:
                    continue

                if y0 >= footer_limit:
                    continue

                text = clean_text(raw_text)

                if not text:
                    continue

                paragraph_index += 1

                documents.append(
                    {
                        "chunk_id": (
                            f"pdf-{path.stem}"
                            f"-p{page_number:04d}"
                            f"-b{paragraph_index:03d}"
                        ),
                        "text": text,
                        "source": str(path),
                        "source_file": path.name,
                        "document_type": "pdf",
                        "page_number": page_number,
                        "paragraph_index": paragraph_index,
                        "position": (
                            f"x0={x0:.1f},"
                            f"y0={y0:.1f},"
                            f"x1={x1:.1f},"
                            f"y1={y1:.1f}"
                        ),
                    }
                )

            if paragraph_index == 0:
                empty_pages.append(page_number)

    finally:
        document.close()

    if not documents:
        raise ValueError(
            "PDF没有可提取的正文；"
            "它可能是扫描件、空PDF，"
            "或只有被过滤的页眉页脚"
        )

    return {
        "source": str(path),
        "source_file": path.name,
        "page_count": page_count,
        "document_count": len(documents),
        "empty_pages": empty_pages,
        "documents": documents,
    }


def main():
    parser = argparse.ArgumentParser(
        description="检查文本型PDF的解析结果"
    )
    parser.add_argument(
        "pdf_path",
        help="需要解析的PDF路径",
    )
    args = parser.parse_args()

    report = load_pdf(args.pdf_path)

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()