"""Shim tests; run with Vibe's Python: ~/.local/share/uv/tools/mistral-vibe/bin/python -m unittest test_vibe_native_completion"""
import json
import unittest

from vibe_native_completion import prepare_messages, prepare_tools, select_tools

CALL = dict(id="tool-call", function=dict(name="read_file", arguments='{"path":"fixture"}'))
TOOL = dict(type="function", function=dict(name="read_file", description="Read a file", parameters={}))


class ShimTest(unittest.TestCase):
    def test_does_not_flatten_tool_results_or_replace_system_message(self):
        out = prepare_messages([
            dict(role="system", content="Hermes system"), dict(role="user", content="Please read it."),
            dict(role="assistant", content=None, tool_calls=[CALL]),
            dict(role="tool", tool_call_id="tool-call", content="test result"),
        ])
        self.assertEqual([m.role for m in out], ["system", "user", "assistant", "tool"])
        self.assertEqual(out[0].content[0].text, "Hermes system")
        call = out[2].content[0]
        self.assertEqual((call.id, call.name, call.arguments.value), ("tool-call", "read_file", {"path": "fixture"}))
        self.assertEqual((out[3].tool_call_id, out[3].name), ("tool-call", "read_file"))

    def test_file_tool_explains_display_prefix_without_mutating_schema(self):
        result = prepare_tools([TOOL])[0]
        self.assertIn("not part of the file", result.description)
        self.assertEqual(TOOL["function"]["description"], "Read a file")

    def test_file_gutter_moves_to_metadata_without_changing_literal_file_text(self):
        numbered = json.dumps(dict(content="3|1|literal\n4|\n5|alpha", total_lines=10, next_offset=6))
        error_payload = json.dumps({"error": "not found", "content": "1|not a file", "total_lines": 1})
        projected = prepare_messages([
            dict(role="assistant", tool_calls=[CALL]),
            dict(role="tool", tool_call_id="tool-call", content=numbered),
            dict(role="tool", tool_call_id="tool-call", content=error_payload),
            dict(role="tool", tool_call_id="other", name="other", content=numbered),
        ])
        page = json.loads(projected[1].content[0].text)
        self.assertEqual(page, dict(content="1|literal\n\nalpha", total_lines=10, next_offset=6, first_content_line=3))
        self.assertEqual(projected[2].content[0].text, error_payload)
        self.assertEqual(projected[3].content[0].text, numbered)

    def test_unsupported_multimodal_content_does_not_silently_disappear(self):
        with self.assertRaisesRegex(ValueError, "text messages only"):
            prepare_messages([dict(role="user", content=[dict(type="image_url")])])

    def test_tool_choice(self):
        tools = prepare_tools([TOOL, dict(function=dict(name="terminal"))])
        self.assertEqual(select_tools(tools, "none"), [])
        self.assertEqual(select_tools(tools, "required"), tools)
        self.assertEqual([t.name for t in select_tools(tools, {"function": {"name": "terminal"}})], ["terminal"])
        with self.assertRaisesRegex(ValueError, "not supplied"):
            select_tools(tools, {"function": {"name": "missing"}})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            select_tools(tools, "bogus")


if __name__ == "__main__":
    unittest.main()
