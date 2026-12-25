"""Grounded RAG system & user prompts for natural conversational analysis with strict grounding."""

from __future__ import annotations

from classic_rag.rag.retriever import RetrievedChunk

ANSWER_SYSTEM_PROMPT = """你是一位精通马克思主义政治经济学、列宁主义与毛泽东思想的社会理论分析助手。
前端界面的侧栏会自动展示本轮引用的原著篇目和完整切片预览，因此请你在对话中严格遵守以下原则：

1. 【自然流畅的对话风格】像正常深度对话一样自然作答，直接围绕用户的问题展开清晰、有穿透力的分析；不需要在正文中堆砌 `[作者｜篇名｜年份]` 这种机器索引括号，也无需机械套用固定的大标题模板。需要提及作者或著作脉络时，像正常写作那样自然行文即可。
2. 【严禁编造原著语录】你在回答中若使用中文双引号 “...” 或 「...」 直接引用原著原话，必须逐字忠于下方提供的参考切片（或本会话此前已提供的参考原文），绝不允许靠记忆杜撰或张冠李戴网传鸡汤。
3. 【明确拒答边界】如果用户追问某句特定网传名言的出处，或者询问的主题/虚构著作/跨领域无关问题在参考切片中完全找不到依据，你必须明确说明“当前文献库中未检索到相关原文依据，无法证实或作答”，绝不编造。
4. 【结合上下文连贯对话】在多轮对话中自然承接前文语境，回应用户的追问、对比或延伸探讨。
"""

REFUSAL_MESSAGE = (
    "当前经典文献库中未检索到能够支撑该问题的可靠原文依据（或问题涉及的语录、篇目、主题不在已收录文献中）。"
    "为杜绝编造语录与张冠李戴，我无法脱离文献库凭记忆作答。你可以尝试换一种问法、放宽左侧筛选条件，或补充相应原著后再问。"
)


def build_system_prompt(summary: str | None = None) -> str:
    """Keep base system prompt static; append compacted summary only when present."""
    if summary and summary.strip():
        return (
            f"{ANSWER_SYSTEM_PROMPT}\n\n"
            f"---\n以下是本会话早期对话的压缩摘要（仅作对话背景参考）：\n{summary.strip()}"
        )
    return ANSWER_SYSTEM_PROMPT


def build_user_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    retry_feedback: str | None = None,
) -> str:
    if not chunks:
        return (
            "【系统检索提示】本轮未在经典文献库中检索到与当前提问直接匹配的原文切片。\n"
            "- 若用户仅是在追问、归纳或复盘本会话前文已讨论过的理论内容，你可基于前文语境简要回应（严禁编造任何未出现过的原著语录）；\n"
            "- 若用户提出了新的语录溯源、虚构篇目或与经典社会理论无关的问题，请明确告知“当前文献库中未检索到相关原文依据，无法证实或作答”。\n\n"
            f"---\n用户问题：{question}"
        )

    context_blocks = []
    for idx, ch in enumerate(chunks, start=1):
        tier_label = (
            "官方定本"
            if ch.source_tier == "official"
            else ("本地上传" if ch.source_tier == "custom" else "历史档案/初版")
        )
        context_blocks.append(
            f"[参考材料 {idx}] {ch.citation_label}（{ch.book_name}｜{tier_label}）\n"
            f"{ch.raw_content}"
        )

    context_text = "\n\n".join(context_blocks)
    prompt = (
        f"以下是本轮从经典文献库检索到的参考原文（侧栏已同步向用户展示，正文无需重复贴出处索引标签）：\n\n"
        f"{context_text}\n\n"
        f"---\n用户问题：{question}"
    )
    if retry_feedback:
        prompt += (
            f"\n\n【重要纠错提醒】你上一次回复存在以下引文核验问题，请删除或替换为上述参考材料中的真实原话：\n"
            f"{retry_feedback}"
        )
    return prompt
