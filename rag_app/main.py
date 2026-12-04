import argparse
import json

from dotenv import load_dotenv

from rag_app.config import load_config
from rag_app.service import (
    answer_question,
    get_index_status,
    index_documents,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chroma与真实Reranker版RAG"
    )

    parser.add_argument(
        "--question",
        required=True,
        help="需要查询的问题",
    )

    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="直接使用已有Chroma索引",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    load_dotenv()

    try:
        config = load_config()

        if args.skip_index:
            index_report = get_index_status(config)
        else:
            index_report = index_documents(config)

        answer = answer_question(
            config=config,
            question=args.question,
        )

        output = {
            "index": index_report,
            **answer,
        }

        print(
            json.dumps(
                output,
                ensure_ascii=False,
                indent=2,
            )
        )

        return 0

    except (
        OSError,
        ValueError,
        RuntimeError,
        TimeoutError,
    ) as error:
        print(f"运行失败：{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())