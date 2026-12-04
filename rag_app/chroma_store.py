import chromadb


_LOCATION_FIELDS = (
    "source_file",
    "document_type",
    "page_number",
    "paragraph_index",
    "position",
)


def validate_collection_metadata(
    collection,
    expected_model,
    expected_dimension=None,
):
    metadata = collection.metadata or {}

    stored_model = metadata.get("embedding_model")
    stored_dimension = metadata.get("dimension")

    if stored_model != expected_model:
        raise ValueError(
            "Collection的Embedding模型冲突："
            f"库中是{stored_model!r}，"
            f"当前配置是{expected_model!r}"
        )

    if not isinstance(stored_dimension, int):
        raise ValueError(
            "Collection缺少有效的dimension元数据"
        )

    if (
        expected_dimension is not None
        and stored_dimension != expected_dimension
    ):
        raise ValueError(
            "Collection的Embedding维度冲突："
            f"库中是{stored_dimension}维，"
            f"当前向量是{expected_dimension}维"
        )

    return stored_dimension


def create_or_load_collection(
    path,
    name,
    embedding_model,
    dimension,
):
    try:
        client = chromadb.PersistentClient(
            path=str(path)
        )

        collection = client.get_or_create_collection(
            name=name,
            metadata={
                "embedding_model": embedding_model,
                "dimension": dimension,
            },
            configuration={
                "hnsw": {
                    "space": "cosine",
                }
            },
            embedding_function=None,
        )
    except Exception as error:
        raise RuntimeError(
            f"创建或读取Chroma Collection失败：{error}"
        ) from error

    validate_collection_metadata(
        collection=collection,
        expected_model=embedding_model,
        expected_dimension=dimension,
    )

    return collection


def load_existing_collection(
    path,
    name,
    embedding_model,
):
    try:
        client = chromadb.PersistentClient(
            path=str(path)
        )

        collection = client.get_collection(
            name=name,
            embedding_function=None,
        )
    except Exception as error:
        raise RuntimeError(
            "读取已有Chroma Collection失败，"
            "请先调用/index建立索引："
            f"{error}"
        ) from error

    validate_collection_metadata(
        collection=collection,
        expected_model=embedding_model,
    )

    return collection


def upsert_documents(
    collection,
    documents,
    vectors,
    embedding_model,
    dimension,
):
    if len(documents) != len(vectors):
        raise ValueError(
            "Document数量与Embedding数量不同"
        )

    if not documents:
        raise ValueError(
            "没有可写入的Document"
        )

    ids = []
    texts = []
    metadatas = []

    for document, vector in zip(
        documents,
        vectors,
    ):
        if len(vector) != dimension:
            raise ValueError(
                f"Chunk {document['chunk_id']}"
                "的向量维度错误"
            )

        metadata = {
            "chunk_id": document["chunk_id"],
            "source": document["source"],
            "embedding_model": embedding_model,
            "dimension": dimension,
        }

        for field in _LOCATION_FIELDS:
            if field in document:
                metadata[field] = document[field]

        ids.append(document["chunk_id"])
        texts.append(document["text"])
        metadatas.append(metadata)

    if len(ids) != len(set(ids)):
        raise ValueError(
            "待写入数据包含重复的chunk_id"
        )

    before_count = collection.count()

    try:
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )
    except Exception as error:
        raise RuntimeError(
            f"写入Chroma失败：{error}"
        ) from error

    after_count = collection.count()

    return {
        "before_count": before_count,
        "after_count": after_count,
        "input_count": len(documents),
    }


def query_collection(
    collection,
    query_vector,
    embedding_model,
    top_k,
):
    if collection.count() == 0:
        raise ValueError(
            "Chroma Collection为空，无法检索"
        )

    dimension = validate_collection_metadata(
        collection=collection,
        expected_model=embedding_model,
        expected_dimension=len(query_vector),
    )

    if len(query_vector) != dimension:
        raise ValueError(
            "Query向量维度与Collection维度不同"
        )

    result_count = min(
        top_k,
        collection.count(),
    )

    try:
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=result_count,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )
    except Exception as error:
        raise RuntimeError(
            f"Chroma检索失败：{error}"
        ) from error

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    evidence = []

    for chunk_id, text, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
    ):
        item = {
            "chunk_id": chunk_id,
            "text": text,
            "source": metadata["source"],
            "distance": round(
                float(distance),
                6,
            ),
            "score": round(
                1.0 - float(distance),
                6,
            ),
            "score_type": "cosine_similarity",
        }

        for field in _LOCATION_FIELDS:
            if field in metadata:
                item[field] = metadata[field]

        evidence.append(item)

    return evidence