"""
Agentic Orchestration and Compliance Routing Module.

This module defines the core LangGraph state machine for the Financial Research
& Strategy Agent. It manages the cyclic workflow between the primary Analyst Agent
(which formulates strategies and invokes tools) and the Compliance Bouncer (which
evaluates the agent's output against internal firm guidelines and checks for
hallucinations). It supports multi-provider LLM execution to allow for seamless
swapping between local, open-source, and proprietary models.
"""

import sys
import os
import json
from typing import TypedDict, Annotated, Any, Dict

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    AIMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# Provider Imports
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================
# Configuration & Tool Registry
# ==========================================

# Dynamically append the parent directory to the system path to import the tool registry.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from tool_registry import agent_tools, TOOL_MAP


# ==========================================
# 1. Model Factory
# ==========================================


def get_model(provider: str = "groq") -> Any:
    """
    Instantiates and returns the configured Large Language Model (LLM) client.

    This factory function allows the agent to dynamically switch between different
    foundational models depending on cost, latency, or privacy requirements. It
    automatically binds the globally registered tools to the chosen LLM.

    Parameters
    ----------
    provider : str, default="groq"
        The identifier for the desired LLM provider (e.g., 'anthropic', 'openai',
        'local', 'groq', 'gemini').

    Returns
    -------
    Any
        A LangChain runnable LLM object with the agent's tools bound to it.

    Raises
    ------
    ValueError
        If an unsupported provider string is passed.
    """
    if provider == "anthropic":
        llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)
    elif provider == "openai":
        llm = ChatOpenAI(model="gpt-4o", temperature=0)
    elif provider == "local":
        llm = ChatOllama(model="llama3.1", temperature=0)
    elif provider == "groq":
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    elif provider == "gemini":
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0)
    else:
        raise ValueError(f"Provider '{provider}' not supported.")

    # Bind the tools so the LLM knows what functions it is allowed to call.
    return llm.bind_tools(agent_tools)


# ==========================================
# 2. State Definition
# ==========================================


class AgentState(TypedDict):
    """
    Represents the internal state of the LangGraph state machine.

    Attributes
    ----------
    messages : list
        The chronological sequence of conversational messages. The `add_messages`
        reducer ensures that new messages returned by nodes are appended to the
        existing list rather than overwriting it.
    """

    messages: Annotated[list, add_messages]


# ==========================================
# 3. Nodes (The Actors)
# ==========================================


def call_model(state: AgentState, config: RunnableConfig) -> Dict[str, list]:
    """
    The primary 'Analyst' node that generates responses and tool calls.

    This node injects the core persona and instructions via a SystemMessage
    (if not already present) and invokes the configured LLM with the current
    message history.

    Parameters
    ----------
    state : AgentState
        The current state of the graph, containing the message history.
    config : Dict[str, Any]
        LangGraph configuration dictionary containing the injected LLM instance.

    Returns
    -------
    Dict[str, list]
        A dictionary containing the LLM's new message to be appended to the state.
    """
    llm = config.get("configurable", {}).get("model")
    messages = state["messages"]

    # Ensure the system prompt is always guiding the agent's behavior.
    if not any(isinstance(m, SystemMessage) for m in messages):
        system_prompt = (
            "You are a senior financial strategy analyst.\n"
            "To answer user queries, you must:\n"
            "1. First, call `query_internal_kb` to check internal firm guidelines.\n"
            "2. Second, call `get_stock_prices` and/or `get_latest_news` to gather live market data.\n"
            "3. Finally, synthesize a strategic recommendation that strictly adheres to the guidelines.\n\n"
            "CRITICAL INSTRUCTION: You must use the native tool-calling API. Do NOT output raw text, XML, or <function> tags for tools."
        )
        messages = [SystemMessage(content=system_prompt)] + messages

    response = llm.invoke(messages)
    return {"messages": [response]}


def execute_tools(state: AgentState) -> Dict[str, list]:
    """
    Executes local Python functions requested by the Analyst node.

    This node parses the most recent AIMessage for tool calls, looks up the
    corresponding Python function in the `TOOL_MAP`, executes it, and formats
    the return data into a `ToolMessage`.

    Parameters
    ----------
    state : AgentState
        The current state of the graph.

    Returns
    -------
    Dict[str, list]
        A dictionary containing a list of `ToolMessage` objects representing
        the results of the executed functions.
    """
    messages = state["messages"]
    last_msg = messages[-1]
    tool_responses = []

    # Verify the last message actually contained instructions to execute a tool.
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        for tc in last_msg.tool_calls:
            print(f"  -> Executing Tool: {tc['name']} with args: {tc['args']}")

            # Execute the mapped function by unpacking the arguments dictionary.
            result = TOOL_MAP[tc["name"]](**tc["args"])

            # Append the result wrapped in a LangChain ToolMessage.
            tool_responses.append(
                ToolMessage(content=json.dumps(result), tool_call_id=tc["id"])
            )

    return {"messages": tool_responses}


def evaluate_draft(state: AgentState, config: RunnableConfig) -> Dict[str, list]:
    """
    The 'Bouncer' node that enforces firm compliance and fact-checks outputs.

    This node acts as an internal auditor. It first checks the message history
    to ensure the `query_internal_kb` tool was utilized. If passed, it prompts
    the LLM to act as a strict evaluator to review the drafted strategy for
    hallucinations or factual errors before releasing it to the user.

    Parameters
    ----------
    state : AgentState
        The current state containing the drafted response.
    config : Dict[str, Any]
        LangGraph configuration containing the LLM used for the evaluation prompt.

    Returns
    -------
    Dict[str, list]
        A dictionary containing either a rejection `HumanMessage` forcing the
        agent to rewrite, or an `AIMessage` granting final approval.
    """
    messages = state["messages"]
    draft = messages[-1].content

    # ---------------------------------------------------------
    # Check 1: Tool Utilization Compliance
    # ---------------------------------------------------------
    used_kb = False
    for m in messages:
        if hasattr(m, "tool_calls") and m.tool_calls:
            for tc in m.tool_calls:
                if tc["name"] == "query_internal_kb":
                    used_kb = True
                    break

    if not used_kb:
        print("\n  [Bouncer] 🚨 REJECTED: Agent bypassed internal guidelines.")
        reject_msg = (
            "BOUNCER REJECTION: You failed to use the `query_internal_kb` tool. "
            "You MUST consult internal guidelines before answering. Try again."
        )
        # Acting as a HumanMessage forces the agent to process the rejection as a new prompt.
        return {"messages": [HumanMessage(content=reject_msg, name="Bouncer")]}

    # ---------------------------------------------------------
    # Check 2: Hallucination & Fact Check
    # ---------------------------------------------------------
    llm = config.get("configurable", {}).get("model")
    eval_prompt = (
        "You are a strict Financial Compliance Bouncer.\n"
        "Review this draft strategy for obvious factual errors or hallucinations "
        "(e.g., claiming Amazon pays a dividend, making up fake mergers).\n\n"
        f"Draft: {draft}\n\n"
        "If it contains factual errors, reply exactly with 'FAIL: [Reason]'.\n"
        "If it is factually sound, reply exactly with 'PASS'."
    )

    print("\n  [Bouncer] 🔍 Fact-checking draft...")
    eval_response = llm.invoke([SystemMessage(content=eval_prompt)])

    if "FAIL" in eval_response.content:
        print(f"  [Bouncer] 🚨 REJECTED: {eval_response.content}")
        return {
            "messages": [
                HumanMessage(
                    content=f"BOUNCER REJECTION: Your draft failed compliance. {eval_response.content}. Please rewrite.",
                    name="Bouncer",
                )
            ]
        }

    print("  [Bouncer] ✅ APPROVED: Draft passed all checks.")

    # Inject a hidden sentinel string so the routing logic knows to terminate the graph.
    return {"messages": [AIMessage(content="FINAL_APPROVAL_GRANTED", name="Bouncer")]}


# ==========================================
# 4. Routing Logic (The Edges)
# ==========================================


def should_continue(state: AgentState) -> str:
    """
    Determines if the Analyst agent needs to execute tools or submit its draft.
    """
    last_msg = state["messages"][-1]

    # If the LLM returned tool calls, route to the tool execution node.
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "execute_tools"

    # If no tools are called, the agent believes it has finished its draft.
    return "evaluate_draft"


def bouncer_decision(state: AgentState) -> str:
    """
    Routes the graph to completion or forces a rewrite based on the Bouncer's verdict.
    """
    last_msg = state["messages"][-1]

    # Check for the sentinel approval string injected by the evaluate_draft node.
    if "FINAL_APPROVAL_GRANTED" in last_msg.content:
        return END

    # If rejected, loop back to the primary agent to try again.
    return "agent"


# ==========================================
# 5. Graph Compilation
# ==========================================

workflow = StateGraph(AgentState)

# Register the nodes
workflow.add_node("agent", call_model)
workflow.add_node("execute_tools", execute_tools)
workflow.add_node("evaluate_draft", evaluate_draft)

# Define the data flow
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge(
    "execute_tools", "agent"
)  # Always return to the agent after tools run
workflow.add_conditional_edges("evaluate_draft", bouncer_decision)

# Compile the graph into an executable application
app = workflow.compile()


# ==========================================
# 6. CLI Execution
# ==========================================

if __name__ == "__main__":
    print(
        "\n[1] Anthropic | [2] OpenAI | [3] Local (Ollama) | [4] Groq (Free) | [5] Gemini"
    )
    choice = input("Select your Brain: ").strip()

    provider_map = {
        "1": "anthropic",
        "2": "openai",
        "3": "local",
        "4": "groq",
        "5": "gemini",
    }

    provider = provider_map.get(choice, "groq")
    selected_llm = get_model(provider)

    print("\n" + "=" * 50)
    user_input = input("Enter your research request: ").strip()

    if not user_input:
        user_input = (
            "Analyze market conditions for a moderate-risk portfolio. Check news too."
        )

    print("=" * 50)

    # Initialize the graph state with the human's request
    inputs = {"messages": [HumanMessage(content=user_input)]}
    config = {"configurable": {"model": selected_llm}}

    print(f"\nInitiating Agentic Loop using {provider.upper()}...\n")

    # Stream the execution to monitor the nodes firing in real-time
    for output in app.stream(inputs, config=config, stream_mode="values"):
        last_message = output["messages"][-1]

        # Extract and display the final draft, which sits immediately before
        # the Bouncer's hidden "FINAL_APPROVAL_GRANTED" tag in the message list.
        if (
            getattr(last_message, "name", "") == "Bouncer"
            and "FINAL_APPROVAL_GRANTED" in last_message.content
        ):
            final_draft = output["messages"][-2].content
            print(
                f"\n[{provider.upper()} FINAL STRATEGY]:\n{'-' * 50}\n{final_draft}\n{'-' * 50}"
            )
