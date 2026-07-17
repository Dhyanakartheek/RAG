"""
RAG prompt templates — assembles the final LLM prompt from its components.

This is the **only place** where prompt structure is defined. To customise
the output format, citation style, language, or constraints, edit or extend
these templates — nothing else in the pipeline needs to change.

Usage::

    from rag_agent.prompts import get_template

    template = get_template("default")
    prompt_str = template.build(
        system_instruction="You are a Ford assistant.",
        context="Ford F-150 has a towing capacity of 13,000 lbs.",
        question="What is the towing capacity of the Ford F-150?",
    )
"""

from __future__ import annotations

from .base_prompt import BasePrompt


# ---------------------------------------------------------------------------
# Default RAG template
# ---------------------------------------------------------------------------

class RAGPromptTemplate(BasePrompt):
    """
    Standard RAG prompt template.

    Structure:
        {system_instruction}

        ── Context ──
        {context}

        ── Question ──
        {question}

        ── Answer ──
    """

    TEMPLATE = """{system_instruction}

────────────────────────────────────────────
CONTEXT (use ONLY this information to answer):
────────────────────────────────────────────
{context}

────────────────────────────────────────────
QUESTION: {question}
────────────────────────────────────────────

ANSWER:"""

    def build(
        self,
        context: str,
        question: str,
        system_instruction: str = "",
        history: str = "",
        **kwargs,
    ) -> str:
        system = system_instruction or (
            "You are a helpful AI assistant. Answer the question using ONLY the provided context. "
            "If the answer is not in the context, say: "
            "\"I don't have enough information to answer this based on the provided documents.\""
        )
        return self.TEMPLATE.format(
            system_instruction=system,
            context=context.strip(),
            question=question.strip(),
        )


# ---------------------------------------------------------------------------
# Conversational RAG template (with memory)
# ---------------------------------------------------------------------------

class ConversationalRAGTemplate(BasePrompt):
    """
    RAG template that includes conversation history for multi-turn agents.
    """

    TEMPLATE = """{system_instruction}

────────────────────────────────────────────
CONVERSATION HISTORY:
────────────────────────────────────────────
{history}

────────────────────────────────────────────
CONTEXT (use ONLY this information to answer):
────────────────────────────────────────────
{context}

────────────────────────────────────────────
QUESTION: {question}
────────────────────────────────────────────

ANSWER:"""

    def build(
        self,
        context: str,
        question: str,
        system_instruction: str = "",
        history: str = "",
        **kwargs,
    ) -> str:
        system = system_instruction or (
            "You are a helpful AI assistant with access to conversation history. "
            "Answer using ONLY the provided context and conversation history. "
            "If the answer is not in the context, say so clearly."
        )
        history_str = history.strip() if history else "(No previous conversation)"
        return self.TEMPLATE.format(
            system_instruction=system,
            history=history_str,
            context=context.strip(),
            question=question.strip(),
        )


# ---------------------------------------------------------------------------
# Cited RAG template (forces the LLM to cite sources)
# ---------------------------------------------------------------------------

class CitedRAGTemplate(BasePrompt):
    """
    RAG template that instructs the LLM to cite source document names.
    """

    TEMPLATE = """{system_instruction}

────────────────────────────────────────────
CONTEXT (with source labels):
────────────────────────────────────────────
{context}

────────────────────────────────────────────
QUESTION: {question}

INSTRUCTIONS:
- Answer ONLY from the context above.
- After each key claim, cite the source in brackets: [source_name].
- If the answer is not in the context, say: "Not found in the provided documents."
────────────────────────────────────────────

ANSWER:"""

    def build(
        self,
        context: str,
        question: str,
        system_instruction: str = "",
        history: str = "",
        **kwargs,
    ) -> str:
        system = system_instruction or (
            "You are a precise AI assistant that always cites its sources."
        )
        return self.TEMPLATE.format(
            system_instruction=system,
            context=context.strip(),
            question=question.strip(),
        )


# ---------------------------------------------------------------------------
# Registry & factory
# ---------------------------------------------------------------------------

_TEMPLATE_REGISTRY: dict[str, type[BasePrompt]] = {
    "default":         RAGPromptTemplate,
    "conversational":  ConversationalRAGTemplate,
    "cited":           CitedRAGTemplate,
}


def get_template(name: str = "default") -> BasePrompt:
    """
    Return an instantiated prompt template by name.

    Args:
        name: Template key — ``"default"``, ``"conversational"``, or ``"cited"``.

    Returns:
        An instantiated :class:`BasePrompt` subclass.

    Raises:
        ValueError: If the template name is not recognised.
    """
    cls = _TEMPLATE_REGISTRY.get(name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown prompt template: '{name}'. "
            f"Available: {', '.join(_TEMPLATE_REGISTRY.keys())}."
        )
    return cls()
