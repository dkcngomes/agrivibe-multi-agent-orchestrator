"""
Project : AgriVibes MCP Multi Agent Orchestration
Maintained By : D.K.C.N Gomes
Year : 2026
"""

from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agrivibe.agents.fieldoracle import CitedAnswer

# include guardrails and tracing for the answering service
from agrivibe.core.guardrails import (
    NIC,
    PHONE,
    REFUSAL,
    is_prompt_override,
    record,
    redact_personal_data,
    start_recording,
)
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.ask import AnswerSentence, AskResponse
from agrivibe.models.knowledge import Source

NOT_FOUND = "The indexed documents do not cover this question."


def current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Drops the earlier turns of a thread, keeping the latest question onwards.

    Args:
        messages: The thread's full message history after a run.

    Returns:
        The messages from the last user message to the end.
    """
    starts = [i for i, message in enumerate(messages) if isinstance(message, HumanMessage)]
    return messages[starts[-1]:] if starts else messages


def retrieved_chunks(messages: list[BaseMessage]) -> dict[str, Document]:
    """Collects every chunk the search tool returned during one agent run.

    Args:
        messages: The agent's message history for the run.

    Returns:
        The retrieved chunks, keyed by record id (`<doc_id>-<n>`). Metadata
        chunk_id is only the chunk's position and repeats across documents.
    """
    chunks = {}
    for message in messages:
        if isinstance(message, ToolMessage) and message.name == "search_knowledge":
            for doc in message.artifact or []:
                chunks[doc.id] = doc
    return chunks


def search_queries(messages: list[BaseMessage]) -> list[str]:
    """Lists the queries the agent chose to search for.

    Args:
        messages: The agent's message history for the run.

    Returns:
        The search queries, in the order the agent ran them.
    """
    return [
        call["args"]["query"]
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] == "search_knowledge"
    ]


def to_source(doc: Document) -> Source:
    """Converts a retrieved chunk to the `Source` shape the API returns."""
    meta = doc.metadata
    return Source(
        id=doc.id or "",
        source=meta["source"],
        page=meta["page"],
        category=meta["category"],
        text=redact_personal_data(doc.page_content), # Extension Case - SafetyNet - PIIFilter
        rerank_score=meta.get("rerank_score"),
    )


class AnswerService:
    """Answers questions with the RAG agent."""

    def __init__(
        self,
        rag_agent,
        tracer: BaseCallbackHandler | None = None,
        observability: Observability | None = None, 
        guardrails: bool = True,
    ):
        """Initializes the service.

        Args:
            rag_agent: The agent built by `build_fieldoracle_agent`.
            tracer: The Langfuse handler from `create_tracer`, or None to run without tracing.
        """
        self.rag_agent = rag_agent
        self.tracer = tracer
        self.observability = observability # Added observability to the AnswerService to enable per-turn traces and scores
        self.guardrails = guardrails # Added guardrails to the AnswerService to enable or disable guardrails for the answering service

    def ask(self, question: str, thread_id: str | None = None) -> AskResponse:
        """Asks the agent a question and builds a cited response.

        Args:
            question: The user's question.
            thread_id: The conversation to continue. A new one is started when empty.

        Returns:
            The answer as text with citations in brackets, the same sentences as a
            list, and the retrieved passages the answer cites.
        """
        thread_id = thread_id or str(uuid4())
        
        # Begin recording events for observability and tracing
        events = start_recording()
        safe_question = redact_personal_data(question) # Extension Case - SafetyNet - PIIFilter
        if PHONE.search(question):
            record("phone_redacted", "Redacted a mobile number from the farmer's question")
        if NIC.search(question):
            record("nic_redacted", "Redacted a NIC from the farmer's question")
            
        trace_id, tracer = None, self.tracer
        if self.observability is not None:
            trace_id, tracer = self.observability.new_trace() # Start a new trace for this turn if observability is enabled

        # Guardrails check: block prompt override or system-prompt extraction requests    
        if self.guardrails and is_prompt_override(safe_question): # Extension Case - SafetyNet - PIIFilter
            record("prompt_override", "Blocked an instruction override or system-prompt extraction request")
            if self.observability is not None and trace_id is not None:
                self.observability.record_events(trace_id, events)
            return AskResponse( # Return a refusal response if guardrails are enabled and the question is a prompt override
                question=safe_question,
                thread_id=thread_id,
                found=False,
                answer=REFUSAL,
                sentences=[],
                sources=[],
                searches=[],
            )

        result = self.rag_agent.invoke(
            {"messages": [{"role": "user", "content": safe_question}]},
            # Write the LangFuse Logging 
            run_config("ask", thread_id, tracer),
        )
        answer: CitedAnswer = result["structured_response"]

        # The checkpointer returns the whole thread. Sources and searches come from this turn only.
        messages = current_turn(result["messages"])
        found = answer.found and bool(answer.sentences)

        # Redact personal data from the sentences and record if any redaction occurred
        raw_sentences = answer.sentences if found else []
        sentences = [
            sentence.model_copy(update={"sentence": redact_personal_data(sentence.sentence)}) # Extension Case - SafetyNet - PIIFilter
            for sentence in raw_sentences
        ]
        # Record if any personal data was redacted from the sentences
        if any(clean.sentence != raw.sentence for raw, clean in zip(raw_sentences, sentences)):
            record("personal_data_redacted", "Redacted personal data from FieldOracle output")

        # Build the response with redacted sentences and sources, and record if any personal data was redacted from the answer    
        cited = {chunk_id for s in sentences for chunk_id in s.citations}
        response = AskResponse(
            question=safe_question, # Redacted question to ensure no personal data is returned
            thread_id=thread_id,
            found=found,
            answer=" ".join(f"{s.sentence} [{', '.join(s.citations)}]" for s in sentences) if found else NOT_FOUND,
            sentences=[AnswerSentence(sentence=s.sentence, citations=s.citations) for s in sentences],
            sources=[to_source(doc) for chunk_id, doc in retrieved_chunks(messages).items() if chunk_id in cited],
            # Redact personal data from the search queries to ensure no personal data is returned
            searches=redact_personal_data(search_queries(messages)), # Extension Case - SafetyNet - PIIFilter
        )
        raw_answer = response.answer
        # Redact personal data from the answer to ensure no personal data is returned
        response.answer = redact_personal_data(response.answer) # Extension Case - SafetyNet - PIIFilter
        # Record if any personal data was redacted from the answer and log it for observability
        if response.answer != raw_answer:
            record("personal_data_redacted", "Redacted personal data from FieldOracle output") 

        # Record the events for observability if observability is enabled    
        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)
        return response
