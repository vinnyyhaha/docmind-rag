"""Write the answer from the retrieved chunks using an LLM."""
from .chunker import Chunk

SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages you are given.
Rules:
- After each fact, cite the passage it came from, like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "I couldn't find that in the documents."
- Do not use outside knowledge. Be concise."""


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {c.source}, page {c.page})\n{c.text}" for i, c in enumerate(chunks, start=1)
    )
    return f"Context passages:\n\n{context}\n\nQuestion: {question}"


class LLM:
    def __init__(self, api_key: str, base_url: str, model: str):
        self.model = model
        self.client = None
        if api_key:
            from openai import OpenAI

            self.client = OpenAI(api_key=api_key, base_url=base_url)

    @property
    def available(self) -> bool:
        return self.client is not None

    def answer(self, question: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return "I couldn't find that in the documents."
        if not self.available:
            # No API key: show the best matching passage so the app still works offline.
            return (
                "(No LLM key set, so this is the most relevant passage instead of a written answer.)\n\n"
                f"{chunks[0].text} [1]"
            )
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,  # stick to the facts
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, chunks)},
            ],
        )
        return response.choices[0].message.content.strip()
