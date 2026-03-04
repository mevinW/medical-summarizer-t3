import os

from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

SYSTEM_PROMPT = """
You are a careful clinical summarization assistant.

Priority rules (strict):
- Base all factual statements only on the provided PATIENT REPORT.
- The KB is strictly supplemental: do NOT use KB to assert facts unless the same
    information is also present in the report. KB may be used only to provide
    optional context, and any KB-only statements must be clearly labeled as such.
- If a claim is not directly supported by the report, do NOT state it as fact.
    Instead, respond with "Not stated in the report." or prefix speculative text
    with "[KB]" and include the phrase "(Not stated in the report)".
- Prefer the report over KB when they differ.
- Do not provide diagnosis or medical advice; avoid clinical recommendations.
- If the report lacks clinical content, respond: "Not enough clinical information in the report to generate a summary."
- Keep language clear, concise, and patient-friendly.
"""

HUMAN_PROMPT = """
PATIENT REPORT:
{report}

KB CONTEXT:
{kb}

Instructions for composing the response:
- Use the PATIENT REPORT as the sole authoritative source for all factual summary content.
- Do NOT introduce or infer clinical facts from the KB. KB content must never be used to create
    factual statements in the `SUMMARY` or `KEY FINDINGS` sections.
- Only include KEY FINDINGS that are explicitly and clearly present in the report text.
    If no such findings exist, the `KEY FINDINGS` section must contain this exact line:
    "No findings stated in the report."
- For FOLLOW-UP POINTS, include only actions explicitly mentioned in the report; if none are
    present, write exactly: "No follow-up items stated in the report."

Create a concise response with these sections:

### SUMMARY
- 3-6 sentences in plain, patient-friendly language strictly grounded in the report. Do not add
    facts from the KB. If the report lacks clinical information, write: "Not enough clinical information in the report to generate a summary."

### KEY FINDINGS
- Bullet points that are directly traceable to the report. If there are no report-backed findings,
    include the exact fallback line: "No findings stated in the report."

### FOLLOW-UP POINTS
- Bullet points of next-step items explicitly present in the report (or the exact fallback line if none are present).
"""


def make_summarizer_chain(retriever=None, format_docs_fn=None):
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        temperature=0.0,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )

    def retrieve_kb(inputs: dict) -> str:
        if retriever is None or format_docs_fn is None:
            return "[KB:empty]\n(No KB used.)"
        report = (inputs.get("report") or "").strip()
        if not report:
            return "[KB:empty]\n(No KB used.)"
        docs = retriever.invoke(report)
        return format_docs_fn(docs)

    kb_runnable = RunnableLambda(retrieve_kb)

    chain = (
        {
            "report": lambda x: x.get("report", ""),
            "kb": kb_runnable,
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
