import math


def cosine_similarity(first_vector, second_vector):
    if not first_vector or not second_vector:
        raise ValueError("参与计算的向量不能为空")

    if len(first_vector) != len(second_vector):
        raise ValueError(
            "向量维度不同："
            f"{len(first_vector)}和{len(second_vector)}"
        )

    dot_product = sum(
        first * second
        for first, second in zip(
            first_vector,
            second_vector,
        )
    )

    first_length = math.sqrt(
        sum(value * value for value in first_vector)
    )
    second_length = math.sqrt(
        sum(value * value for value in second_vector)
    )

    if first_length == 0 or second_length == 0:
        raise ValueError(
            "零向量不能计算余弦相似度"
        )

    return dot_product / (
        first_length * second_length
    )


def retrieve(
    question_vector,
    documents,
    document_vectors,
    top_k,
):
    if len(documents) != len(document_vectors):
        raise ValueError(
            "Document数量与Embedding数量不同："
            f"{len(documents)}和{len(document_vectors)}"
        )

    scored_documents = []

    for document, vector in zip(
        documents,
        document_vectors,
    ):
        similarity = cosine_similarity(
            question_vector,
            vector,
        )

        scored_documents.append(
            {
                **document,
                "score": similarity,
                "similarity": similarity,
            }
        )

    scored_documents.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return scored_documents[:top_k]