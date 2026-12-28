import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import json

from autogen import GroupChat, GroupChatManager
from agent.retriever_agent import RetrieverAgent
from agent.reasoning_agent import ReasoningAgent


def wants_query_update(content):
    """True when a ReasoningAgent reply asks for another retrieval (response_type "query_update")."""
    try:
        return json.loads(content).get("response_type") == "query_update"
    except (TypeError, ValueError, AttributeError):
        return False


def make_selector(retriever, reasoner):
    """Speaker order of the iterative refinement loop: retrieve, answer; after an answer, retrieve again (with the
    reasoner's updated query) only when it replied with a query_update, else end the chat (None)."""
    def select(last_speaker, groupchat):
        if last_speaker is retriever:
            return reasoner
        if last_speaker is reasoner:
            return retriever if wants_query_update(groupchat.messages[-1]["content"]) else None
        return retriever  # the opening message
    return select


def create_groupchat(args):
    """
    Initializes a GroupChat with RetrieverAgent and ReasoningAgent.
    """
    retriever = RetrieverAgent(args)
    reasoner = ReasoningAgent(args)

    groupchat = GroupChat(
        agents=[retriever, reasoner],
        messages=[],
        max_round=2 * args.max_iter,  # one round = a retrieval and an answer (the opening message is not counted)
        speaker_selection_method=make_selector(retriever, reasoner),
    )

    manager = GroupChatManager(
        groupchat=groupchat,
        llm_config=False  # no default config since agents already use args
    )
    return manager
