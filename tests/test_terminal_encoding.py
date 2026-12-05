import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from rich.console import Console

from frontier.terminal import FrontierTerminal
from frontier.skills import SkillRegistry


class TerminalEncodingTests(unittest.TestCase):
    def test_console_streams_are_reconfigured_to_utf8(self):
        from frontier.app import configure_utf8_streams

        class Stream:
            def __init__(self):
                self.options = None

            def reconfigure(self, **kwargs):
                self.options = kwargs

        streams = [Stream(), Stream()]
        configure_utf8_streams(streams)
        self.assertEqual([s.options for s in streams], [
            {"encoding": "utf-8", "errors": "replace"},
            {"encoding": "utf-8", "errors": "replace"},
        ])

    def make_terminal(self, folder, output):
        terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
        terminal.provider.list_models = lambda: []
        return terminal

    def test_banner_uses_valid_terminal_punctuation(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            terminal.provider.list_models = lambda: []
            terminal._banner()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        self.assertNotIn("\u00c2\u00b7", output.getvalue())
        self.assertNotIn("\u00e2\u20ac\u2013", output.getvalue())

    def test_skills_tools_and_agents_commands_render_live_capability_state(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = self.make_terminal(folder, output)
            terminal.skills = SkillRegistry([], state_path=folder + "/skills.json")
            terminal._skills_command("")
            terminal._tools_command()
            terminal._agents_command()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        text = output.getvalue()
        self.assertIn("No matching local skills", text)
        self.assertIn("Available tools", text)
        self.assertIn("Model-based agents", text)

    def test_skill_preview_and_one_request_selection_respect_enabled_state(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            skill = root / "sample-skill"
            skill.mkdir()
            (skill / "SKILL.md").write_text(
                "---\nname: sample-skill\ndescription: Sample workflow.\n---\nSample instructions.\n",
                encoding="utf-8",
            )
            terminal = FrontierTerminal.__new__(FrontierTerminal)
            output = io.StringIO()
            terminal.console = Console(file=output, width=120)
            terminal.skills = SkillRegistry([root], state_path=root / "state.json")
            with patch.object(terminal, "_send") as send:
                terminal._skills_command("use sample-skill Explain this result")
                send.assert_not_called()
                terminal.skills.enable("sample-skill")
                terminal._skills_command("match sample skill")
                send.assert_not_called()
                terminal._skills_command("use sample-skill Explain this result")
                send.assert_called_once()
                self.assertEqual(send.call_args.args, ("Explain this result",))
                self.assertEqual(send.call_args.kwargs["skill"].name, "sample-skill")
            self.assertIn("sample-skill is disabled", output.getvalue())
            self.assertIn("sample-skill — Sample workflow.", output.getvalue())

    def test_benchmark_defers_when_gpu_workload_is_active(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = self.make_terminal(folder, output)
            terminal.model = "selected-local-model"
            snapshot = SimpleNamespace(gpu_utilization_percent=58, cpu_percent=40)
            with patch("frontier.terminal.collect_resource_snapshot", return_value=snapshot), \
                 patch("frontier.terminal.run_benchmark", side_effect=AssertionError("must not infer")):
                terminal._benchmark()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        self.assertIn("Benchmark deferred", output.getvalue())

    def test_benchmark_defers_while_roblox_runs_even_if_gpu_is_temporarily_idle(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = self.make_terminal(folder, output)
            terminal.model = "selected-local-model"
            snapshot = SimpleNamespace(gpu_utilization_percent=3, cpu_percent=5)
            with patch("frontier.terminal.collect_resource_snapshot", return_value=snapshot), \
                 patch("frontier.terminal.protected_workload_active", return_value=True), \
                 patch("frontier.terminal.run_benchmark", side_effect=AssertionError("must not infer")):
                terminal._benchmark()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        self.assertIn("Benchmark deferred because Roblox is running", output.getvalue())


if __name__ == "__main__":
    unittest.main()
