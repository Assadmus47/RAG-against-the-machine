"""Answer generation with a local Qwen model."""

from typing import Dict, List

from .models import Chunk

from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_CONTEXT_CHARS = 8000

SYSTEM_PROMPT = (
    "You answer questions about the vLLM codebase. "
    "Use only the provided context. "
    "If the answer is not in the context, say you don't know. "
    "Answer in a few sentences."
)

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def build_messages(
    question: str,
    chunks: List[Chunk],
    max_context_chars: int = MAX_CONTEXT_CHARS,
) -> List[Dict[str, str]]:
    """Build the chat messages sent to the model.

    Args:
        question: The user question.
        chunks: The retrieved chunks, best first.
        max_context_chars: Character budget for the context; chunks are
        added best first and stop before the budget is exceeded.

    Returns:
        The chat messages: a system instruction and a user turn
        containing the context and the question.
    """
    parts: List[str] = []
    used = 0
    for i, chunk in enumerate(chunks, start=1):
        part = f"[Source {i}: {chunk.file_path}]\n{chunk.text}"
        if used + len(part) > max_context_chars:
            break
        parts.append(part)
        used += len(part)
    context = "\n\n".join(parts)
    user_content = f"Context:\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class Generator:
    """Generate answers to questions from retrieved chunks with a local LLM.

    Attributes:
        tokenizer: The model tokenizer.
        model: The causal language model.
        max_new_tokens: Maximum number of tokens generated per answer.
    """

    def __init__(
        self, model_name: str = DEFAULT_MODEL, max_new_tokens: int = 256
    ) -> None:
        """Load the tokenizer and the model once.

        Args:
            model_name: Hugging Face model identifier.
            max_new_tokens: Maximum number of tokens generated per answer.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.max_new_tokens = max_new_tokens

    def answer(self, question: str, chunks: List[Chunk]) -> str:
        """Generate an answer grounded in the given chunks.

        Args:
            question: The user question.
            chunks: The retrieved chunks, best first.

        Returns:
            The generated answer text.
        """
        messages = build_messages(question, chunks)
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(text, return_tensors="pt")
        output = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens
        )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return str(answer).strip()
