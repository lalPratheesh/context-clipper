import unittest
from context_clipper import (
    Message,
    Clipper,
    TokenBudgetExceeded,
    pack,
    dict_to_message,
    message_to_dict,
    count_tokens,
)


class TestContextClipper(unittest.TestCase):
    def setUp(self):
        self.mock_messages = [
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

    def test_dict_conversion_roundtrip(self):
        raw = {
            "role": "tool",
            "content": "Result data",
            "sticky": False,
            "priority": 0,
            "tool_call_id": "call_999",
            "name": "calc"
        }
        msg = dict_to_message(raw)
        self.assertEqual(msg.role, "tool")
        self.assertEqual(msg.content, "Result data")
        self.assertEqual(msg.priority, 0)
        self.assertEqual(msg.metadata, {"tool_call_id": "call_999", "name": "calc"})
        
        back_to_dict = message_to_dict(msg)
        self.assertEqual(back_to_dict["tool_call_id"], "call_999")
        self.assertEqual(back_to_dict["name"], "calc")

    def test_sticky_budget_exceeded(self):
        with self.assertRaises(TokenBudgetExceeded):
            pack(self.mock_messages, max_tokens=10)

    def test_pure_shedding_no_summarizer(self):
        packed = pack(self.mock_messages, max_tokens=220, summarizer_cb=None)
        total_toks = sum(count_tokens(m, include_framing=True) for m in packed)
        self.assertLessEqual(total_toks, 220)
        # Verify priority 0 tool error was shed
        contents = [str(d["content"]) for d in packed]
        self.assertFalse(any("Error 504" in c for c in contents))

    def test_rolling_middle_summarization(self):
        def mock_summarizer(text: str) -> str:
            return "Condensed summary of older entanglement and topological qubit discussion."

        packed = pack(self.mock_messages, max_tokens=160, summarizer_cb=mock_summarizer)
        total_toks = sum(count_tokens(m, include_framing=True) for m in packed)
        self.assertLessEqual(total_toks, 160)
        
        contents = [str(d["content"]) for d in packed]
        self.assertTrue(any("Summary of older conversation" in c for c in contents))
        self.assertFalse(any("Error 504" in c for c in contents))
        self.assertEqual(packed[0]["role"], "system")
        self.assertEqual(packed[-1]["role"], "user")

    def test_clipper_class(self):
        clipper = Clipper(max_tokens=220)
        packed = clipper.pack(self.mock_messages)
        self.assertLessEqual(sum(count_tokens(m, include_framing=True) for m in packed), 220)


if __name__ == "__main__":
    unittest.main()
