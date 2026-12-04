import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def validate_embeddings(
    vectors,
    expected_count,
    expected_dimension=None,
):
    if len(vectors) != expected_count:
        raise ValueError(
            "Embedding数量错误："
            f"期望{expected_count}个，实际{len(vectors)}个"
        )

    if not vectors:
        raise ValueError("Embedding结果不能为空")

    dimension = len(vectors[0])

    if dimension == 0:
        raise ValueError("Embedding向量不能为空")

    if (
        expected_dimension is not None
        and dimension != expected_dimension
    ):
        raise ValueError(
            "Embedding维度错误："
            f"期望{expected_dimension}，实际{dimension}"
        )

    for index, vector in enumerate(vectors):
        if not isinstance(vector, list):
            raise ValueError(
                f"第{index}个Embedding不是列表"
            )

        if len(vector) != dimension:
            raise ValueError(
                "Embedding维度不一致："
                f"第0个是{dimension}维，"
                f"第{index}个是{len(vector)}维"
            )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            for value in vector
        ):
            raise ValueError(
                f"第{index}个Embedding含有非数字元素"
            )

    return dimension


def request_embedding(
    texts,
    base_url,
    model,
    timeout=60,
):
    request_body = json.dumps(
        {
            "model": model,
            "input": texts,
            "truncate": False,
        }
    ).encode("utf-8")

    request = Request(
        url=f"{base_url}/api/embed",
        data=request_body,
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(
            request,
            timeout=timeout,
        ) as response:
            response_text = response.read().decode(
                "utf-8"
            )
    except HTTPError as error:
        detail = error.read().decode(
            "utf-8",
            errors="replace",
        )
        raise ValueError(
            f"Ollama返回HTTP {error.code}：{detail}"
        ) from error
    except URLError as error:
        raise ValueError(
            "无法连接Ollama服务，"
            f"请检查地址和服务状态：{error.reason}"
        ) from error
    except TimeoutError as error:
        raise ValueError(
            "Ollama Embedding请求超时"
        ) from error

    try:
        response_data = json.loads(response_text)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Ollama返回的内容不是合法JSON"
        ) from error

    vectors = response_data.get("embeddings")

    if not isinstance(vectors, list):
        raise ValueError(
            "Ollama响应中缺少embeddings列表"
        )

    validate_embeddings(
        vectors=vectors,
        expected_count=len(texts),
    )

    return vectors


def embed_texts(
    texts,
    base_url,
    model,
    batch_size,
):
    if not isinstance(texts, list) or not texts:
        raise ValueError(
            "texts必须是非空字符串列表"
        )

    if any(
        not isinstance(text, str) or not text.strip()
        for text in texts
    ):
        raise ValueError(
            "每个待Embedding文本都必须是非空字符串"
        )

    all_vectors = []
    mappings = []
    expected_dimension = None

    for batch_index, start in enumerate(
        range(0, len(texts), batch_size)
    ):
        batch_texts = texts[start:start + batch_size]

        batch_vectors = request_embedding(
            texts=batch_texts,
            base_url=base_url,
            model=model,
        )

        dimension = validate_embeddings(
            vectors=batch_vectors,
            expected_count=len(batch_texts),
            expected_dimension=expected_dimension,
        )

        if expected_dimension is None:
            expected_dimension = dimension

        for vector_index, vector in enumerate(
            batch_vectors
        ):
            input_index = start + vector_index

            all_vectors.append(vector)
            mappings.append(
                {
                    "input_index": input_index,
                    "batch_index": batch_index,
                    "vector_index": vector_index,
                    "dimension": dimension,
                }
            )

    return {
        "model": model,
        "dimension": expected_dimension,
        "batch_size": batch_size,
        "vectors": all_vectors,
        "mappings": mappings,
    }