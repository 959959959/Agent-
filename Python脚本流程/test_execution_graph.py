import unittest

from live_clip_agent.execution_graph import default_execution_graph, next_pending_node


class ExecutionGraphTests(unittest.TestCase):
    def test_required_node_runs_after_optional_dependency_is_skipped(self):
        graph = default_execution_graph()
        for node in graph["nodes"]:
            if node["id"] == "font_style":
                node["status"] = "pending"
            elif node["id"] == "flower_text_sfx":
                node["enabled"] = False
                node["status"] = "skipped"
            else:
                node["status"] = "completed"

        self.assertEqual(next_pending_node(graph)["id"], "font_style")


if __name__ == "__main__":
    unittest.main()
