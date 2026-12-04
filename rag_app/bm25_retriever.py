import jieba
from rank_bm25 import BM25Okapi


_LOCATION_FIELDS = (
    "source_file",
    "document_type",
    "page_number",
    "paragraph_index",
    "position",
)


def tokenize(text):
    if not isinstance(text, str):
        raise ValueError(
            "待分词内容必须是字符串"
        )

    cleaned = text.strip().lower()

    if not cleaned:
        return []

    return [
        token.strip()
        for token in jieba.lcut(cleaned)
        if token.strip()
    ]


def load_bm25_documents(collection):
    try:
        result = collection.get(
            include=["documents", "metadatas"]
        )
    except Exception as error:
        raise RuntimeError(
            f"读取BM25语料失败：{error}"
        ) from error

    ids = result.get("ids") or []
    texts = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    if not ids:
        raise ValueError(
            "Chroma Collection为空，"
            "无法建立BM25语料"
        )

    if not (
        len(ids) == len(texts) == len(metadatas)
    ):
        raise ValueError(
            "Chroma中的ID、文本和"
            "Metadata数量不一致"
        )

    documents = []

    for chunk_id, text, metadata in zip(
        ids,
        texts,
        metadatas,
    ):
        if not text or not text.strip():
            raise ValueError(
                f"Chunk {chunk_id}的文本为空"
            )

        item = {
            "chunk_id": chunk_id,
            "text": text,
            "source": metadata["source"],
        }

        for field in _LOCATION_FIELDS:
            if field in metadata:
                item[field] = metadata[field]

        documents.append(item)

    return documents


def retrieve_bm25(
    question,
    collection,
    top_k,
):
    if not isinstance(question, str):
        raise ValueError(
            "BM25问题必须是字符串"
        )

    question_tokens = tokenize(question)

    if not question_tokens:
        raise ValueError(
            "BM25问题不能为空"
        )

    if top_k < 1:
        raise ValueError(
            "BM25 top_k必须大于0"
        )

    documents = load_bm25_documents(collection)
    corpus_tokens = [
        tokenize(document["text"])
        for document in documents
    ]

    if any(
        not tokens
        for tokens in corpus_tokens
    ):
        raise ValueError(
            "BM25语料中存在无法分词的空文档"
        )

    model = BM25Okapi(corpus_tokens)
    scores = model.get_scores(
        question_tokens
    )

    ranked = sorted(
        zip(
            documents,
            corpus_tokens,
            scores,
        ),
        key=lambda item: float(item[2]),
        reverse=True,
    )

    results = []
    query_token_set = set(question_tokens)

    for document, document_tokens, raw_score in ranked:
        if not query_token_set.intersection(
            document_tokens
        ):
            continue

        item = dict(document)
        item["bm25_score"] = round(
            float(raw_score),
            6,
        )
        item["score_type"] = "bm25"
        results.append(item)

    return results[:min(top_k, len(results))]