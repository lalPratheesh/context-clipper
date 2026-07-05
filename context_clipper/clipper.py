"""
context-clipper: Lightweight, framework-agnostic Python library for intelligent
LLM context window management and memory heap packing.

Treats the conversation window as a prioritized memory heap to intelligently shed
low-priority noise or summarize intermediate turns while strictly protecting
critical system instructions and recent context.
"""

import functools
import heapq
import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Union, Tuple

try:
    import tiktoken
except ImportError:
    tiktoken = None

logger = logging.getLogger("context_clipper")


class TokenBudgetExceeded(Exception):
    """
    Raised when the token budget is exceeded by sticky=True messages alone.
    
    Since sticky messages cannot be removed or summarized, exceeding the token
    budget with sticky messages represents an unrecoverable state.
    """
    pass


@dataclass
class Message:
    """
    Represents a conversational message in the prioritized memory heap.
    
    Attributes:
        role: The conversational role (e.g., "system", "user", "assistant", "tool").
        content: The message content (text string, structured content blocks, or None).
        sticky: If True, this message CANNOT be removed or summarized.
        priority: Integer priority (higher number = higher priority to keep).
                  Default conversational turns are 1. Low-priority noise is < 1.
        metadata: Optional dictionary storing extra fields (e.g., tool_calls, name).
    """
    role: str
    content: Any
    sticky: bool = False
    priority: int = 1
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Converts the Message object back into a standard OpenAI/Anthropic dictionary format.
        Merges role and content with any stored metadata (e.g., tool_calls, name).
        """
        res = {"role": self.role, "content": self.content}
        if self.metadata:
            res.update(self.metadata)
        return res


def dict_to_message(d: Union[Dict[str, Any], Message]) -> Message:
    """
    Converts a standard dictionary (e.g., OpenAI/Anthropic style) into a Message object.
    Extracts sticky and priority flags if present, moving any other extra fields into metadata.
    """
    if isinstance(d, Message):
        return d

    role = str(d.get("role", "user"))
    content = d.get("content", "")
    sticky = bool(d.get("sticky", False))
    priority = int(d.get("priority", 1))
    
    # Store any extra keys (like tool_calls, tool_call_id, name) in metadata
    reserved_keys = {"role", "content", "sticky", "priority"}
    extra_keys = {k: v for k, v in d.items() if k not in reserved_keys}
    
    metadata = None
    if "metadata" in extra_keys and isinstance(extra_keys["metadata"], dict):
        metadata = dict(extra_keys["metadata"])
        del extra_keys["metadata"]
        metadata.update(extra_keys)
    elif extra_keys:
        metadata = extra_keys
        
    return Message(
        role=role,
        content=content,
        sticky=sticky,
        priority=priority,
        metadata=metadata if metadata else None
    )


def message_to_dict(msg: Union[Message, Dict[str, Any]]) -> Dict[str, Any]:
    """Helper function to convert a Message (or dict) to a standard dictionary."""
    if isinstance(msg, Message):
        return msg.to_dict()
    return dict(msg)


@functools.lru_cache(maxsize=32)
def _get_tokenizer(model: str):
    """Retrieves and caches the tiktoken encoding for the specified model."""
    if tiktoken is None:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        # Fallback to cl100k_base for unknown models
        return tiktoken.get_encoding("cl100k_base")


def _get_text_for_counting(content: Any) -> str:
    """Safely extracts a string representation of content for token counting."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, dict)):
        try:
            return json.dumps(content, ensure_ascii=False)
        except Exception:
            return str(content)
    return str(content)


def count_tokens(
    content: Union[str, list, dict, Message],
    model: str = "gpt-4o",
    include_framing: bool = False
) -> int:
    """
    Robust, cached token counter using tiktoken.
    If tiktoken is not installed, falls back to a rough character-count heuristic (chars / 4)
    and logs a warning.
    
    Args:
        content: The text, dictionary, list, or Message to count tokens for.
        model: The target LLM tokenizer model name.
        include_framing: If True and content is a Message or dict with role, adds
                         approximate message framing overhead (4 tokens + role tokens).
    """
    framing_tokens = 0
    if isinstance(content, Message):
        text = _get_text_for_counting(content.content)
        if include_framing:
            framing_tokens = 4 + count_tokens(content.role, model=model, include_framing=False)
    elif isinstance(content, dict) and "content" in content:
        text = _get_text_for_counting(content["content"])
        if include_framing and "role" in content:
            framing_tokens = 4 + count_tokens(str(content["role"]), model=model, include_framing=False)
    else:
        text = _get_text_for_counting(content)

    if not text:
        return framing_tokens

    enc = _get_tokenizer(model)
    if enc is not None:
        base_tokens = len(enc.encode(text))
    else:
        logger.warning(
            "tiktoken is not installed or unavailable. "
            "Falling back to character-count heuristic (len // 4)."
        )
        base_tokens = max(1, len(text) // 4)
        
    return base_tokens + framing_tokens


class Clipper:
    """
    Core packing engine that treats the conversation window as a prioritized memory heap.
    """
    def __init__(
        self,
        max_tokens: int,
        tokenizer_model: str = "gpt-4o",
        summarizer_cb: Optional[Callable[[str], str]] = None
    ):
        self.max_tokens = max_tokens
        self.tokenizer_model = tokenizer_model
        self.summarizer_cb = summarizer_cb

    def pack(self, messages: Union[List[Message], List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Packs the message list within max_tokens budget using the 3-phase waterfall strategy."""
        return pack(
            messages=messages,
            max_tokens=self.max_tokens,
            tokenizer_model=self.tokenizer_model,
            summarizer_cb=self.summarizer_cb
        )


def pack(
    messages: Union[List[Message], List[Dict[str, Any]]],
    max_tokens: int,
    tokenizer_model: str = "gpt-4o",
    summarizer_cb: Optional[Callable[[str], str]] = None
) -> List[Dict[str, Any]]:
    """
    Intelligently packs a conversation history into a target token budget using a 3-phase
    waterfall strategy:
    
    Phase 1: Total Protection. Guarantee all sticky=True messages are preserved. If sticky
             messages alone exceed max_tokens, raises TokenBudgetExceeded.
    Phase 2: Priority-Based Shedding. Uses a min-heap (heapq) to shed low-priority messages.
             When summarizer_cb is provided, initial shedding targets below-default priority (< 1)
             noise (e.g., tool errors, failed searches) so they aren't wasted in summaries.
             When summarizer_cb is None, sheds across all non-sticky messages until within budget.
    Phase 3: Rolling Middle-Summarization. If summarizer_cb is provided and budget is still tight,
             condenses a sequential block of older intermediate turns into a single summary
             message while preserving recent conversational tail turns.
    
    Args:
        messages: List of Message objects or standard OpenAI/Anthropic dictionaries.
        max_tokens: Maximum allowed token count for the returned window.
        tokenizer_model: Name of the tokenizer model for accurate token counting.
        summarizer_cb: Optional callback function taking conversation text and returning a summary.
        
    Returns:
        List of standard dictionaries matching OpenAI/Anthropic message formats.
    """
    if not messages:
        return []

    # Convert all inputs to Message objects
    msg_objects: List[Message] = [dict_to_message(m) for m in messages]
    
    # Precompute tokens for each message
    # Store as tuples: (original_index, Message, token_count)
    indexed_msgs: List[Tuple[int, Message, int]] = [
        (i, msg, count_tokens(msg, model=tokenizer_model, include_framing=True))
        for i, msg in enumerate(msg_objects)
    ]
    
    total_tokens = sum(t for _, _, t in indexed_msgs)
    if total_tokens <= max_tokens:
        # Fast path: already within budget
        return [m.to_dict() for _, m, _ in indexed_msgs]
        
    # --- Phase 1: Total Protection ---
    # Guarantee all sticky=True messages are preserved exactly as they are.
    sticky_msgs = [(i, m, t) for i, m, t in indexed_msgs if m.sticky]
    sticky_tokens = sum(t for _, _, t in sticky_msgs)
    
    if sticky_tokens > max_tokens:
        raise TokenBudgetExceeded(
            f"Token budget exceeded by sticky messages alone: "
            f"{sticky_tokens} sticky tokens > {max_tokens} max_tokens budget."
        )
        
    non_sticky_msgs = [(i, m, t) for i, m, t in indexed_msgs if not m.sticky]
    
    def get_current_total(ns_list: List[Tuple[int, Message, int]]) -> int:
        return sticky_tokens + sum(t for _, _, t in ns_list)
        
    current_tokens = get_current_total(non_sticky_msgs)
    
    # --- Phase 2 (Part A): Priority-Based Shedding of Low-Priority Noise ---
    # If summarizer_cb is provided, we first shed non-sticky messages with lower-than-default
    # priority (priority < 1, e.g., web search failures, error logs, debug traces).
    # Why? We want to drop noise rather than wasting LLM tokens summarizing it.
    # If summarizer_cb is None, we shed across ALL non-sticky messages until <= max_tokens.
    shed_threshold = 1 if summarizer_cb is not None else float('inf')
    
    to_shed = [(m.priority, i, m, t) for i, m, t in non_sticky_msgs if m.priority < shed_threshold]
    retained_ns = [(i, m, t) for i, m, t in non_sticky_msgs if m.priority >= shed_threshold]
    
    if to_shed:
        # Build min-heap by (priority, index) so lowest priority and oldest messages drop first
        heapq.heapify(to_shed)
        while to_shed and (sticky_tokens + sum(t for _, _, _, t in to_shed) + sum(t for _, _, t in retained_ns)) > max_tokens:
            dropped_priority, dropped_idx, dropped_msg, dropped_tokens = heapq.heappop(to_shed)
            logger.debug(f"Shedding low-priority message (priority={dropped_priority}, role={dropped_msg.role})")
            
        # Reconstruct non_sticky_msgs from remaining in heap + retained_ns, sorted by original index
        remaining_shed = [(i, m, t) for _, i, m, t in to_shed]
        non_sticky_msgs = sorted(remaining_shed + retained_ns, key=lambda x: x[0])
        current_tokens = get_current_total(non_sticky_msgs)

    # --- Phase 3: Rolling Middle-Summarization ---
    # If summarizer_cb is provided and budget is still tight, condense older intermediate turns
    # while preserving recent conversational tail.
    if summarizer_cb is not None and current_tokens > max_tokens and len(non_sticky_msgs) >= 1:
        excess = current_tokens - max_tokens
        n = len(non_sticky_msgs)
        k = n  # default to summarizing all non-sticky messages if necessary
        
        # Try preserving recent tail turns (2, then 1, then 0)
        for tail_size in (2, 1, 0):
            if n - tail_size >= 1:
                candidate_k = n - tail_size
                block_tokens = sum(t for _, _, t in non_sticky_msgs[:candidate_k])
                # Estimate summary will take ~100 tokens or 25% of block
                estimated_summary_toks = min(150, max(30, block_tokens // 4))
                if block_tokens - estimated_summary_toks >= excess or tail_size == 0:
                    k = candidate_k
                    break
                    
        block_to_summarize = non_sticky_msgs[:k]
        lines = []
        for _, msg, _ in block_to_summarize:
            lines.append(f"{msg.role.upper()}: {_get_text_for_counting(msg.content)}")
        transcript = "\n\n".join(lines)
        
        try:
            summary_text = summarizer_cb(transcript)
        except Exception as e:
            logger.error(f"summarizer_cb failed with exception: {e}. Falling back to shedding.")
            summary_text = None
            
        if summary_text:
            max_prio = max((msg.priority for _, msg, _ in block_to_summarize), default=1)
            summary_msg = Message(
                role="system",
                content=f"[Summary of older conversation: {summary_text}]",
                sticky=False,
                priority=max_prio
            )
            first_idx = block_to_summarize[0][0]
            summary_tuple = (
                first_idx,
                summary_msg,
                count_tokens(summary_msg, model=tokenizer_model, include_framing=True)
            )
            non_sticky_msgs = [summary_tuple] + non_sticky_msgs[k:]
            current_tokens = get_current_total(non_sticky_msgs)

    # --- Phase 2 (Part B): Final Shedding Fallback ---
    # If still over budget (e.g. summarizer_cb was None, or summary was too long),
    # use min-heap on remaining non-sticky messages to drop lowest priority first.
    if current_tokens > max_tokens and non_sticky_msgs:
        heap = [(msg.priority, i, msg, t) for i, msg, t in non_sticky_msgs]
        heapq.heapify(heap)
        
        while heap and (sticky_tokens + sum(t for _, _, _, t in heap)) > max_tokens:
            dropped_priority, dropped_idx, dropped_msg, dropped_tokens = heapq.heappop(heap)
            logger.debug(f"Fallback shedding message (priority={dropped_priority}, role={dropped_msg.role})")
            
        non_sticky_msgs = sorted([(i, m, t) for _, i, m, t in heap], key=lambda x: x[0])
        
    # Combine sticky and non-sticky messages, sort by original index to maintain chronological order
    final_indexed = sorted(sticky_msgs + non_sticky_msgs, key=lambda x: x[0])
    
    return [m.to_dict() for _, m, _ in final_indexed]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    print("=== Testing context-clipper ===")
    
    # 1. Setup mock conversation
    mock_messages = [
        Message(
            role="system",
            content="You are an expert AI research assistant. Provide detailed, accurate citations.",
            sticky=True,
            priority=100
        ),
        Message(
            role="user",
            content="Can you explain how quantum entanglement works and its applications in quantum computing?",
            priority=1
        ),
        Message(
            role="assistant",
            content="Quantum entanglement is a physical phenomenon that occurs when a group of particles are generated, interact, or share spatial proximity in a way such that the quantum state of each particle of the group cannot be described independently of the state of the others...",
            priority=1
        ),
        Message(
            role="user",
            content="What are the most recent breakthroughs in topological qubits? Please search the web for papers published in 2025 and 2026.",
            priority=1
        ),
        Message(
            role="tool",
            content="Error 504 Gateway Timeout: The search provider failed to respond within 30 seconds. Retrying search query 'topological qubits 2025 2026' also failed with HTTP 500 Internal Server Error.",
            priority=0,
            metadata={"name": "web_search", "tool_call_id": "call_12345"}
        ),
        Message(
            role="assistant",
            content="I encountered a network error while trying to search the web for recent papers. However, based on my existing knowledge base, major progress in topological qubits involves Majorana zero modes...",
            priority=1
        ),
        Message(
            role="user",
            content="That's fine. Please summarize the Majorana zero mode experiments and explain how braiding operations create fault-tolerant logic gates.",
            priority=2
        )
    ]
    
    print(f"\nOriginal message count: {len(mock_messages)}")
    total_orig_tokens = sum(count_tokens(m, include_framing=True) for m in mock_messages)
    print(f"Original total tokens (with framing): {total_orig_tokens}")
    
    def mock_summarizer(text: str) -> str:
        print("\n[Summarizer Callback Triggered] Condensing intermediate conversation...")
        return (
            "User discussed quantum entanglement and asked for recent 2025/2026 papers on topological qubits. "
            "After a web search tool error, assistant explained Majorana zero modes from knowledge base."
        )
        
    target_budget = 160
    print(f"\n--- Running pack() with max_tokens={target_budget} and mock_summarizer ---")
    
    packed_dicts = pack(
        messages=mock_messages,
        max_tokens=target_budget,
        summarizer_cb=mock_summarizer
    )
    
    print(f"\nPacked message count: {len(packed_dicts)}")
    packed_tokens = sum(count_tokens(m, include_framing=True) for m in packed_dicts)
    print(f"Packed total tokens: {packed_tokens} (Budget: {target_budget})")
    print("\nPacked Conversation Window:")
    for idx, d in enumerate(packed_dicts):
        role = d.get("role")
        content = d.get("content")
        print(f"  [{idx}] ROLE: {role:<9} | CONTENT: {str(content)[:80]}...")
        if "metadata" in d or "name" in d or "tool_call_id" in d:
            meta_str = {k: v for k, v in d.items() if k not in ('role', 'content')}
            print(f"        META: {meta_str}")
            
    assert packed_tokens <= target_budget, f"Expected {packed_tokens} <= {target_budget}"
    assert any("Summary of older conversation" in str(d.get("content")) for d in packed_dicts), "Expected summary message in packed output"
    assert not any("Error 504" in str(d.get("content")) for d in packed_dicts), "Expected low-priority web search failure to be shed"
    assert packed_dicts[0]["role"] == "system" and "expert AI research assistant" in packed_dicts[0]["content"], "Expected sticky system prompt to be preserved at index 0"
    assert packed_dicts[-1]["role"] == "user" and "Majorana zero mode experiments" in packed_dicts[-1]["content"], "Expected recent user tail to be preserved at end"
    
    print("\n--- Testing Phase 1 Exception (Sticky Budget Exceeded) ---")
    try:
        pack(messages=mock_messages, max_tokens=10)
        assert False, "Should have raised TokenBudgetExceeded"
    except TokenBudgetExceeded as e:
        print(f"Successfully caught expected exception: {e}")
        
    print("\n--- Testing Pure Phase 2 Shedding (No Summarizer) ---")
    packed_no_sum = pack(messages=mock_messages, max_tokens=220, summarizer_cb=None)
    packed_no_sum_tokens = sum(count_tokens(m, include_framing=True) for m in packed_no_sum)
    print(f"Packed tokens without summarizer (budget 220): {packed_no_sum_tokens} (Messages: {len(packed_no_sum)})")
    assert packed_no_sum_tokens <= 220
    assert not any("Error 504" in str(d.get("content")) for d in packed_no_sum), "Expected web search failure to be shed first"
    
    packed_no_sum_tight = pack(messages=mock_messages, max_tokens=150, summarizer_cb=None)
    packed_no_sum_tight_tokens = sum(count_tokens(m, include_framing=True) for m in packed_no_sum_tight)
    print(f"Packed tokens without summarizer (budget 150): {packed_no_sum_tight_tokens} (Messages: {len(packed_no_sum_tight)})")
    assert packed_no_sum_tight_tokens <= 150
    
    print("\n=== All Tests Passed Successfully! ===")
