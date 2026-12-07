"""
Project : AgriVibes MCP Multi Agent Orchestration
Maintained By : D.K.C.N Gomes
Year : 2026
"""

import time
from datetime import UTC, datetime
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.core.guardrails import NIC, PHONE, record, redact_personal_data, start_recording
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse, Turn
from agrivibe.service.threads import ThreadService


def current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Drops the earlier turns of a thread, keeping the latest message onwards.

    Args:
        messages: The thread's full message history after a run.

    Returns:
        The messages from the last user message to the end.
    """
    starts = [i for i, message in enumerate(messages) if isinstance(message, HumanMessage)]
    return messages[starts[-1]:] if starts else messages


def tools_called(messages: list[BaseMessage]) -> list[str]:
    """Lists the tools the orchestrator called, in order.

    Args:
        messages: The orchestrator's messages for one turn.

    Returns:
        The tool names. A specialist's own tool calls are not here: they stay inside
        the specialist's run.
    """
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]


class ChatService:
    """Runs the farmer's messages through the orchestrator and records each turn."""

    def __init__(
            self,
            orchestrator,
            threads: ThreadService,
            tracer: BaseCallbackHandler | None = None,
            observability: Observability | None = None,
            tags: list[str] | None = None,):
        """Initializes the service.

        Args:
            orchestrator: The agent built by `build_orchestrator`.
            threads: Records each turn and checks that a thread is the farmer's.
            tracer: The Langfuse handler from `create_tracer`, or None to run without tracing.
        """
        self.orchestrator = orchestrator
        self.threads = threads
        self.tracer = tracer
        self.observability = observability
        self.tags = tags or []

    async def chat(self, message: str, user_id: str, thread_id: str | None = None) -> ChatResponse:
        """Sends one message to the orchestrator, records the turn and returns it.

        Args:
            message: What the farmer wrote.
            farmer_id: Who wrote it, as decided by the server. Keys the farmer's threads and memory.
            thread_id: One of the farmer's conversations to continue. A new one is started when empty.

        Returns:
            The reply, the tools the orchestrator called for it, the saved requirements and
            the specialists' findings.

        Raises:
            ThreadNotFound: thread_id is not one of this farmer's conversations.
        """
        requested_thread_id = thread_id
        if requested_thread_id is not None:
            await self.threads.summary(user_id, requested_thread_id)
        thread_id = requested_thread_id or str(uuid4()) #Check if the chat request has a thread_id, if not create a new one
        trace_id, tracer = None, self.tracer 
        if self.observability is not None: 
            trace_id, tracer = self.observability.new_trace()  # setting up the trace_id and tracer for observability if it's enabled       
        started_at, started = datetime.now(UTC), time.monotonic()
        events = start_recording()  # guardrails and tool errors append here during the run

        # Redact personal data from the farmer's input before sending it to the orchestrator
        safe_message = redact_personal_data(message) 

        # Append guardrail events if personal data was redacted from the farmer's input
        if PHONE.search(message):
            record("phone_redacted", "Redacted a mobile number from farmer input")
        if NIC.search(message):
            record("nic_redacted", "Redacted a NIC from farmer input")

        result = await self.orchestrator.ainvoke(
            # The empty findings clear the last question's evidence (see merge_findings).
            {"messages": [{"role": "user", "content": safe_message}], "findings": {}}, 
            
            # Write the LangFuse Logging 
            run_config("chat", thread_id, tracer, user_id, self.tags),
            context=FarmerContext(user_id=user_id),
        )

        # Redact personal data from the orchestrator's output before returning it to the farmer
        raw_answer = result["messages"][-1].text # The orchestrator's last message is the answer to the farmer's question. It may contain personal data that needs to be redacted before returning it to the farmer.
        answer = redact_personal_data(raw_answer)
        
        if answer != raw_answer:
            record("personal_data_redacted", "Redacted personal data from assistant output")
        findings = redact_personal_data(result["findings"])
        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)

        turn = Turn(
            message=safe_message,
            answer=answer,
            guardrails=[name for name, _ in events], # Applied Guardrails and tool errors, recorded in the order they fired. The details are in the trace.
            tools_called=tools_called(current_turn(result["messages"])),
            requirements=redact_personal_data(result.get("requirements")), # The requirements are the specialists' requests for information from the farmer. They are recorded in the trace, but not returned to the farmer.
            findings=findings,
            started_at=started_at,
            seconds=round(time.monotonic() - started, 1),
        )
        # Record the turn in Postgres, which checks that the thread belongs to this farmer.
        await self.threads.record_turn(user_id, thread_id, turn)
        
        return ChatResponse(**turn.model_dump(), thread_id=thread_id)
