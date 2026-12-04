import json

from openai import OpenAI, OpenAIError


_LOCATION_FIELDS = (
    "source_file",
    "document_type",
    "page_number",
    "paragraph_index",
    "position",
)


def build_evidence_text(evidence):
    sections = []

    for item in evidence:
        location = []

        if item.get("source_file"):
            location.append(
                f"file={item['source_file']}"
            )

        if item.get("page_number"):
            location.append(
                f"page={item['page_number']}"
            )

        if item.get("paragraph_index"):
            location.append(
                "paragraph="
                f"{item['paragraph_index']}"
            )

        location_text = (
            " | ".join(location)
            if location
            else item["source"]
        )

        sections.append(
            f"[{item['chunk_id']} | "
            f"{location_text}]\n"
            f"{item['text']}"
        )

    return "\n\n".join(sections)


def validate_model_result(
    model_result,
    evidence,
):
    if not isinstance(model_result, dict):
        raise ValueError(
            "模型输出必须是JSON对象"
        )

    answer = model_result.get("answer")
    used_chunk_ids = model_result.get(
        "used_chunk_ids"
    )

    if (
        not isinstance(answer, str)
        or not answer.strip()
    ):
        raise ValueError(
            "模型输出缺少有效answer"
        )

    if not isinstance(used_chunk_ids, list):
        raise ValueError(
            "模型输出缺少used_chunk_ids列表"
        )

    if not all(
        isinstance(chunk_id, str)
        for chunk_id in used_chunk_ids
    ):
        raise ValueError(
            "used_chunk_ids中的元素必须是字符串"
        )

    available_ids = {
        item["chunk_id"]
        for item in evidence
    }

    unknown_ids = (
        set(used_chunk_ids)
        - available_ids
    )

    if unknown_ids:
        raise ValueError(
            "模型引用了不存在的Chunk："
            f"{sorted(unknown_ids)}"
        )

    return answer.strip(), used_chunk_ids


def generate_answer(
    question,
    evidence,
    model_name,
    api_key,
    base_url,
    evidence_text=None,
):
    if not evidence:
        return {
            "behavior": "refuse",
            "answer": "现有资料不足，无法回答。",
            "citations": [],
            "model": model_name,
            "usage": {},
        }

    if evidence_text is None:
        evidence_text = build_evidence_text(
            evidence
        )

    system_prompt = """
你是一个严格依据证据回答问题的RAG助手。

规则：
1. 只能使用Evidence中的内容回答。
2. Evidence不足时必须回答“现有资料不足，无法回答。”
3. 不得使用模型记忆补充Evidence中没有的信息。
4. used_chunk_ids只能填写Evidence中真实存在的chunk_id。
5. 只输出JSON，不输出Markdown。

输出格式：
{
  "answer": "答案",
  "used_chunk_ids": ["实际使用的chunk_id"]
}
""".strip()

    user_prompt = f"""
Question:
{question}

Evidence:
{evidence_text}
""".strip()

    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60.0,
            max_retries=1,
        )

        response = (
            client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                response_format={
                    "type": "json_object"
                },
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
            )
        )

        content = (
            response.choices[0]
            .message.content
        )

        if not content:
            raise ValueError(
                "模型返回了空内容"
            )

        model_result = json.loads(content)

        answer, used_chunk_ids = (
            validate_model_result(
                model_result,
                evidence,
            )
        )

        evidence_map = {
            item["chunk_id"]: item
            for item in evidence
        }

        citations = []

        for chunk_id in used_chunk_ids:
            evidence_item = evidence_map[
                chunk_id
            ]

            citation = {
                "chunk_id": chunk_id,
                "source": evidence_item[
                    "source"
                ],
            }

            for field in _LOCATION_FIELDS:
                value = evidence_item.get(field)

                if value not in (
                    None,
                    "",
                    0,
                ):
                    citation[field] = value

            citations.append(citation)

        behavior = (
            "refuse"
            if answer
            == "现有资料不足，无法回答。"
            else "answer"
        )

        usage_details = {}
        usage = getattr(
            response,
            "usage",
            None,
        )

        if usage is not None:
            usage_details = {
                "prompt_tokens": int(
                    getattr(
                        usage,
                        "prompt_tokens",
                        0,
                    )
                    or 0
                ),
                "completion_tokens": int(
                    getattr(
                        usage,
                        "completion_tokens",
                        0,
                    )
                    or 0
                ),
                "total_tokens": int(
                    getattr(
                        usage,
                        "total_tokens",
                        0,
                    )
                    or 0
                ),
            }

        return {
            "behavior": behavior,
            "answer": answer,
            "citations": citations,
            "model": model_name,
            "usage": usage_details,
        }

    except json.JSONDecodeError as error:
        raise ValueError(
            "模型没有返回合法JSON"
        ) from error

    except OpenAIError as error:
        raise RuntimeError(
            f"DeepSeek API调用失败：{error}"
        ) from error