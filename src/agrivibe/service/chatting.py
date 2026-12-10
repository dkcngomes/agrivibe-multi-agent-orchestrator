"""
Project : AgriVibes MCP Multi Agent Orchestration
Maintained By : D.K.C.N Gomes
Year : 2026
"""

import re
import time
from datetime import UTC, datetime
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.store.base import BaseStore

from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.core.guardrails import NIC, PHONE, record, redact_personal_data, start_recording
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse, ClarificationState, Turn
from agrivibe.service.threads import ThreadService

# Extension Case - AskFirst - incompleteInfo - max number of iterations.
MAX_CLARIFICATION_QUESTIONS = 2

# Extension Case - AskFirst - incompleteInfo 
# Regex patterns to identify decision questions, field names, and crop problems.
DECISION_ACTION_PATTERN = re.compile(r"\b(?:spray|apply|fertilis\w*|irrigat\w*|treat)\b", re.IGNORECASE)

DECISION_REQUEST_PATTERN = re.compile(r"\b(?:should|can|may|do i need to|is it safe to|recommend|advise)\b",re.IGNORECASE,)

KNOWLEDGE_QUESTION_PATTERN = re.compile(
    r"^\s*(?:how much|how many|how to|how do i|when\b|what(?:'s|\s+is|\s+are|\s+rate|\s+dose|\s+amount))",
    re.IGNORECASE,
)

# Try to find a described crop problem in the message, but avoid mistaking requested actions for problems.
PROBLEM_CONTEXT = re.compile(r"\b(?:for|because of|due to|against)\s+(.+)", re.IGNORECASE)

# try to see if the message contains a field name, either as a named field or in a prepositional phrase
FIELD_ID = re.compile(r"\bSL-PADDY-[A-Z0-9-]+\b", re.IGNORECASE)
FIELD_PREPOSITION = re.compile(r"\b(?:in|at|on)\s+([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+)*)\b")
NAMED_FIELD = re.compile( r"\b([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,2})\s+(?:paddy\s+)?fields?\b")

# Try to remove timeframes from the problem description, as they are not relevant to the problem itself.
TIMEFRAME = re.compile(r"\b(?:this week|next week|today|tomorrow|this season|now)\b.*$", re.IGNORECASE)

# Try to identify messages that are empty or contain only a phrase indicating no detail, returning None in that case.
NO_DETAIL = re.compile(r"^(?:i\s+)?(?:don't|do not|dont)\s+(?:know|sure)|^(?:none|no idea|not sure)$", re.IGNORECASE)

# Extension Case - AskFirst - incompleteInfo
# The following function checks if a message is a decision question by looking for both an action and a request in the message.
def is_decision_question(message: str) -> bool:
    """Decisions need a field and a crop problem; knowledge questions need neither."""
    if KNOWLEDGE_QUESTION_PATTERN.search(message):
        return False
    return bool(DECISION_ACTION_PATTERN.search(message) and DECISION_REQUEST_PATTERN.search(message))

# Extension Case - AskFirst - incompleteInfo
# The following function extracts a field name from a message, 
# if present. It looks for named fields and prepositional phrases indicating a field.
def extract_field(message: str) -> str | None:
    """Find a named field in an initial request; bare replies are handled by pending state."""
    match = FIELD_ID.search(message)
    if match:
        return match.group(0).upper()
    match = NAMED_FIELD.search(message)
    if match:
        name = match.group(1).strip()
        if name.lower() not in {"my", "the", "your"}:
            return name
    match = FIELD_PREPOSITION.search(message)
    if match and match.group(1).lower() not in {"my", "the", "your", "this", "that"}:
        return match.group(1).strip()
    return None

# Extension Case - AskFirst - incompleteInfo
# The following function extracts a described crop problem from a message, if present. 
# It avoids mistaking requested actions for problems.
def extract_problem(message: str) -> str | None:
    """Find a described cause without mistaking the requested action (for example spraying) for it."""
    match = PROBLEM_CONTEXT.search(message)
    if not match:
        return None
    problem = match.group(1).split("?", maxsplit=1)[0]
    problem = TIMEFRAME.sub("", problem) # remove timeframes from the problem description, as they are not relevant to the problem itself.
    problem = re.sub(r"\s+(?:on|in)\s+(?:my|the)\s+(?:paddy\s+)?fields?\b.*$", "", problem, flags=re.IGNORECASE)
    problem = problem.strip(" \t\r\n?.!,")
    if re.fullmatch(r"(?:my |the |this |that )?(?:field|farm|crop|paddy)(?: field)?", problem, re.IGNORECASE):
        return None
    return problem or None

# Extension Case - AskFirst - incompleteInfo
# The following function checks if a message is empty or contains 
# only a phrase indicating no detail, returning None in that case.
def clarification_detail(message: str) -> str | None:
    value = message.strip()
    return None if not value or NO_DETAIL.fullmatch(value) else value

# Extension Case - AskFirst - incompleteInfo
# The following function generates a clarification question based on which required detail (field or problem) is missing from the user's input.
def clarification_question(field: str | None, problem: str | None) -> str:
    if not field:
        return "Which field is this about?"
    if not problem:
        return "What problem are you seeing on the crop?"
    # Validation: This function should only be called when either field or problem is missing. If both are present, it raises a ValueError.
    raise ValueError("A clarification question is only valid when a required detail is missing.")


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
            tags: list[str] | None = None):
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
        # Extension Case - AskFirst - incompleteInfo
        # The following line attempts to get a store from the orchestrator, if it has one. 
        # This is used to retrieve saved farmer data when needed.
        self.store: BaseStore | None = getattr(orchestrator, "store", None)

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
        history = [] # Extension Case - AskFirst - incompleteInfo The history of the thread, if it exists. If not, it will be an empty list.
        if requested_thread_id is not None:
            #  Extension Case - AskFirst - incompleteInfo The thread is retrieved from the threads service,
            #  which checks that it belongs to this farmer. If it doesn't exist, an exception is raised.
            thread = await self.threads.get(user_id, requested_thread_id) 
            # Extension Case - AskFirst - incompleteInfo The history of the thread is extracted from the thread object. If the thread is a dictionary, 
            # the history is accessed via the "history" key. If it's an object, the history is accessed via the history attribute.
            history = thread["history"] if isinstance(thread, dict) else thread.history 
        thread_id = requested_thread_id or str(uuid4()) #Check if the chat request has a thread_id, if not create a new one
        trace_id, tracer = None, self.tracer 
        if self.observability is not None: 
            trace_id, tracer = self.observability.new_trace()  # setting up the trace_id and tracer for observability if it's enabled       
        started_at, started = datetime.now(UTC), time.monotonic()
        events = start_recording()  # guardrails and tool errors append here during the run

        safe_message = redact_personal_data(message)  # Extension Case - SafetyNet - PIIFilter
        # Extension Case - SafetyNet - PIIFilter The message recorded in the turn is the redacted version, 
        # so that personal data is not stored in the database.
        message_for_turn = safe_message 

        # Append guardrail events if personal data was redacted from the farmer's input
        if PHONE.search(message):
            record("phone_redacted", "Redacted a mobile number from farmer input")
        if NIC.search(message):
            record("nic_redacted", "Redacted a NIC from farmer input")

        # Extension Case - AskFirst - incompleteInfo 
        # The pending clarification state is retrieved from the last turn of the thread, if it exists.
        pending = history[-1].clarification if history else None
        intent = safe_message
        field = extract_field(safe_message)
        problem = extract_problem(safe_message)
        questions_asked = 0
        if pending is not None:
            intent = pending.intent
            field, problem = pending.field, pending.problem
            questions_asked = pending.questions_asked
            if pending.awaiting == "field":
                field = clarification_detail(safe_message)
            else:
                problem = clarification_detail(safe_message)
        # get saved field from store if the message is a decision question and no field is provided        
        elif is_decision_question(safe_message):
            saved = await self.store.aget(("farmers", user_id), "farm") if self.store is not None else None
            if saved is not None:
                field = field or saved.value["field_id"]
        # if a decision question is asked and either the field or problem is missing, ask for clarification
        if pending is not None or is_decision_question(safe_message):
            if not field or not problem:
                if questions_asked < MAX_CLARIFICATION_QUESTIONS:
                    question = clarification_question(field, problem)
                    # Extension Case - AskFirst - incompleteInfo The clarification state is updated with the new information
                    clarification = ClarificationState(
                        intent=intent,
                        field=field,
                        problem=problem,
                        questions_asked=questions_asked + 1,
                        awaiting="field" if not field else "problem",
                    )
                    turn = Turn(
                        message=message_for_turn,
                        answer=question,
                        # Extension Case - AskFirst - incompleteInfo The turn's status is set to "needs_clarification" 
                        # to indicate that the assistant is asking for more information.
                        status="needs_clarification", 
                        tools_called=[],
                        requirements=None,
                        clarification=clarification,
                        findings={},
                        started_at=started_at,
                        seconds=round(time.monotonic() - started, 1),
                    )
                    # Extension Case - AskFirst - incompleteInfo The turn is recorded in the threads service, 
                    # which checks that the thread belongs to this farmer.
                    await self.threads.record_turn(user_id, thread_id, turn)
                    if self.observability is not None and trace_id is not None:
                        self.observability.record_events(trace_id, events)
                    return ChatResponse(**turn.model_dump(), thread_id=thread_id)

                # gracefully handle the case where the maximum number of clarification questions has been reached
                answer = "I need both the field and the crop problem before I can assess this."
                turn = Turn(
                    message=message_for_turn,
                    answer=answer,
                    tools_called=[],
                    requirements=None,
                    clarification=ClarificationState(
                        intent=intent,
                        field=field,
                        problem=problem,
                        questions_asked=questions_asked,
                        awaiting="field" if not field else "problem",
                    ),
                    findings={},
                    started_at=started_at,
                    seconds=round(time.monotonic() - started, 1),
                )
                await self.threads.record_turn(user_id, thread_id, turn)
                return ChatResponse(**turn.model_dump(), thread_id=thread_id)
            
            # Extension Case - AskFirst - incompleteInfo If the pending clarification state is not None,
            # the safe_message is constructed to include the intent, field, and problem, 
            # so that the orchestrator has all the necessary information to provide a response.
            if pending is not None:
                safe_message = (
                    f"{intent}\n\nFarmer's field: {field}\nFarmer's crop problem: {problem}"
                )

        result = await self.orchestrator.ainvoke(
            # The empty findings clear the last question's evidence (see merge_findings).
            {"messages": [{"role": "user", "content": safe_message}], "findings": {}}, 
            
            # Write the LangFuse Logging 
            run_config("chat", thread_id, tracer, user_id, self.tags),
            context=FarmerContext(user_id=user_id),
        )

        raw_answer = result["messages"][-1].text # The orchestrator's last message is the answer to the farmer's question. It may contain personal data that needs to be redacted before returning it to the farmer.
        answer = redact_personal_data(raw_answer) # Extension Case - SafetyNet - PIIFilter
        
        if answer != raw_answer:
            record("personal_data_redacted", "Redacted personal data from assistant output")
        findings = redact_personal_data(result["findings"])
        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)

        turn = Turn(
            message=message_for_turn, # The message recorded in the turn is the redacted version, so that personal data is not stored in the database.
            answer=answer,
            guardrails=[name for name, _ in events], # Applied Guardrails and tool errors, recorded in the order they fired. The details are in the trace.
            tools_called=tools_called(current_turn(result["messages"])),
            # The requirements are the specialists' requests for information from the farmer. 
            # They are recorded in the trace, but not returned to the farmer.
            requirements=redact_personal_data(result.get("requirements")), 
            clarification=None, #Extension Case - AskFirst - The clarification state is cleared after the turn is completed, so that the next turn starts fresh.
            findings=findings,
            started_at=started_at,
            seconds=round(time.monotonic() - started, 1),
        )
        # Record the turn in Postgres, which checks that the thread belongs to this farmer.
        await self.threads.record_turn(user_id, thread_id, turn)
        
        return ChatResponse(**turn.model_dump(), thread_id=thread_id)
