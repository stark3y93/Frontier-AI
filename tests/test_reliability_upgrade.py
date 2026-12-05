import io
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import patch

from rich.console import Console

from frontier.intelligence import reasoning_policy, needs_answer_recovery
from frontier.providers.ollama import StreamChunk
from frontier.terminal import (FrontierTerminal, format_expiry, gpu_preload_block_reason,
                               select_inference_options, protected_workload_active,
                               model_vram_requirement_gib)
from frontier.agent import CodingAgent, WorkspaceTools, tool_retry_allowed
from frontier.storage import ConversationStore
from frontier.knowledge import LocalKnowledgeBase


class ReliabilityUpgradeTests(unittest.TestCase):
    def test_reasoning_modes_have_separate_reasoning_and_answer_budgets(self):
        policy = reasoning_policy("deep", "complex")
        self.assertGreater(policy["reasoning_token_budget"], 0)
        self.assertGreater(policy["answer_token_budget"], 0)
        self.assertNotEqual(policy["reasoning_token_budget"], policy["answer_token_budget"])

    def test_blank_or_length_terminated_answer_requests_bounded_recovery(self):
        self.assertTrue(needs_answer_recovery("", "stop"))
        self.assertTrue(needs_answer_recovery("partial", "length"))
        self.assertFalse(needs_answer_recovery("complete", "stop"))

    def test_ollama_stream_preserves_done_reason(self):
        import json
        from frontier.providers.ollama import OllamaProvider
        provider = OllamaProvider()
        event = {"message": {"content": "partial"}, "done": True,
                 "done_reason": "length"}
        seen = {}
        def fake_open(_path, _payload, **kwargs):
            seen.update(kwargs)
            return io.BytesIO((json.dumps(event)+"\n").encode())
        with patch.object(provider, "_open", side_effect=fake_open):
            chunk = list(provider.stream_chat("local", [{"role": "user", "content": "x"}]))[-1]
        self.assertEqual(chunk.done_reason, "length")
        self.assertEqual(seen["timeout"], 180.0)

    def test_benchmark_uses_requested_context_and_records_observed_context(self):
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
            terminal.model = "qwen3:8b"
            terminal.models = []
            terminal.context = 8192
            captured = {}
            def benchmark(_provider, _model, _messages, options, **_kwargs):
                captured["options"] = options
                return {"options": dict(options)}
            with patch("frontier.terminal.collect_resource_snapshot", return_value=type("R", (), {
                    "gpu_utilization_percent": 0, "cpu_percent": 1})()), \
                 patch("frontier.terminal.protected_workload_active", return_value=False), \
                 patch("frontier.terminal.run_benchmark", side_effect=benchmark), \
                 patch.object(terminal.provider, "running_models", return_value=[{"name": "qwen3:8b", "context_length": 8192}]):
                terminal._benchmark()
            self.assertEqual(captured["options"]["num_ctx"], 8192)
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

    def test_benchmark_record_separates_requested_and_api_observed_context(self):
        from frontier.benchmarking import run_benchmark
        class Provider:
            provider_name = "test-provider"
            resource_process_name_prefixes = ()
            resource_process_parent_name_prefixes = {}
            def stream_chat(self, *_args, **_kwargs):
                yield StreamChunk(text="ok", done=True)
            def running_models(self):
                return [{"name": "qwen3:8b", "context_length": 8192}]
        snap = type("R", (), {"available_vram_gib": 1.0, "total_vram_gib": 8.0,
            "gpu_utilization_percent": 0, "available_ram_gib": 10.0, "total_ram_gib": 48.0,
            "cpu_percent": 1, "gpu_name": "RTX", "diagnostic": None})()
        with patch("frontier.benchmarking.collect_resource_snapshot", return_value=snap):
            result = run_benchmark(Provider(), "qwen3:8b", [{"role": "user", "content": "x"}],
                                   {"num_ctx": 8192}, sample_interval=0.02)
        self.assertEqual(result["context"], {"requested_context": 8192, "actual_context": 8192,
                                               "source": "Ollama /api/ps after request"})

    def test_benchmark_captures_answer_only_when_explicitly_requested(self):
        from frontier.benchmarking import run_benchmark
        class Provider:
            provider_name = "test-provider"
            resource_process_name_prefixes = ()
            resource_process_parent_name_prefixes = {}
            def stream_chat(self, *_args, **_kwargs):
                yield StreamChunk(text="synthetic answer", done=True)
        snap = type("R", (), {"available_vram_gib": 1.0, "total_vram_gib": 8.0,
            "gpu_utilization_percent": 0, "available_ram_gib": 10.0, "total_ram_gib": 48.0,
            "cpu_percent": 1, "gpu_name": "RTX", "diagnostic": None})()
        with patch("frontier.benchmarking.collect_resource_snapshot", return_value=snap):
            private = run_benchmark(Provider(), "qwen3:8b", [{"role": "user", "content": "x"}],
                                    sample_interval=0.05)
            scored = run_benchmark(Provider(), "qwen3:8b", [{"role": "user", "content": "x"}],
                                   sample_interval=0.05, include_output=True)
        self.assertNotIn("output_text", private)
        self.assertEqual(scored["output_text"], "synthetic answer")

    def test_browser_status_is_reported_once_from_actual_readiness(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            with patch.object(terminal, "_browser_available", return_value=False):
                terminal._tools_command()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        text = output.getvalue()
        self.assertEqual(text.count("Browser automation"), 1)
        self.assertIn("unavailable", text.lower())

    def test_far_future_expiry_is_not_presented_as_a_real_expiry(self):
        now = datetime(2026, 12, 2, tzinfo=timezone.utc)
        rendered = format_expiry("2319-03-14T19:56:25.645390207Z", now=now)
        self.assertIn("untrusted", rendered.lower())

    def test_status_distinguishes_free_from_total_vram(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            terminal.model = "qwen3:8b"
            terminal.provider.health = lambda: True
            with patch("frontier.terminal.collect_resource_snapshot", return_value=type("R", (), {
                    "available_ram_gib": 20.0, "cpu_percent": 3.0,
                    "gpu_name": "RTX 4060", "gpu_utilization_percent": 4.0,
                    "available_vram_gib": 6.75, "total_vram_gib": 7.99,
                    "project_disk_free_gib": 41.0, "model_store_disk_free_gib": 7.5,
                    "model_store_path": "D:\\OllamaModels"})()):
                terminal._status()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        self.assertIn("6.8 / 8.0 GiB free / total", output.getvalue())
        self.assertIn("model store 7.5 GiB free (D:\\OllamaModels)",
                      " ".join(output.getvalue().split()))

    def test_deep_same_model_math_check_uses_calculator_not_model_self_review(self):
        from types import SimpleNamespace
        class Provider:
            provider_name = "test-provider"
            def __init__(self): self.calls = 0
            def stream_chat(self, *_args, **_kwargs):
                self.calls += 1
                yield StreamChunk(text="578", done=True, done_reason="stop")
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            terminal.model = "qwen3:8b"
            terminal.models = [SimpleNamespace(name=terminal.model, capabilities=())]
            terminal.mode = "deep"
            terminal.provider = Provider()
            with patch("frontier.terminal.collect_resource_snapshot", return_value=SimpleNamespace(
                    cpu_percent=4, available_ram_gib=20, gpu_name="RTX 4060",
                    gpu_utilization_percent=5, available_vram_gib=6.5, total_vram_gib=8)), \
                 patch("frontier.terminal.protected_workload_active", return_value=True):
                terminal._send("Compute 123 + 456")
            self.assertEqual(terminal.provider.calls, 1)
            self.assertIn("Correction: 123 + 456 = 579", terminal.messages[-1]["content"])
            self.assertIn("Deterministic calculator", output.getvalue())
            self.assertNotIn("Same-model self-check", output.getvalue())
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

    def test_fast_mode_corrects_direct_arithmetic_without_an_extra_model_call(self):
        from types import SimpleNamespace
        class Provider:
            provider_name = "test-provider"
            def __init__(self): self.calls = 0
            def stream_chat(self, *_args, **_kwargs):
                self.calls += 1
                yield StreamChunk(text="53557", done=True, done_reason="stop")
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            terminal.model = "qwen3:8b"
            terminal.models = [SimpleNamespace(name=terminal.model, capabilities=())]
            terminal.mode = "fast"
            terminal.provider = Provider()
            with patch("frontier.terminal.collect_resource_snapshot", return_value=SimpleNamespace(
                    cpu_percent=4, available_ram_gib=20, gpu_name="RTX 4060",
                    gpu_utilization_percent=5, available_vram_gib=6.5, total_vram_gib=8)), \
                 patch("frontier.terminal.protected_workload_active", return_value=True):
                terminal._send("Compute 1847 * 29 + 63")
            calls = terminal.provider.calls
            message = terminal.messages[-1]["content"]
            rendered = output.getvalue()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        self.assertEqual(calls, 1)
        self.assertIn("Correction: 1847 * 29 + 63 = 53626", message)
        self.assertIn("Deterministic calculator", rendered)

    def test_live_streaming_leaves_one_final_answer_panel(self):
        from types import SimpleNamespace
        class Provider:
            provider_name = "test-provider"
            def stream_chat(self, *_args, **_kwargs):
                yield StreamChunk(text="One answer.", done=True, done_reason="stop")
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output, width=60))
            terminal.model = "qwen3:8b"
            terminal.models = [SimpleNamespace(name=terminal.model, capabilities=())]
            terminal.mode = "fast"
            terminal.provider = Provider()
            with patch("frontier.terminal.collect_resource_snapshot", return_value=SimpleNamespace(
                    cpu_percent=2, available_ram_gib=20, gpu_name="RTX 4060",
                    gpu_utilization_percent=0, available_vram_gib=6, total_vram_gib=8)), \
                 patch("frontier.terminal.protected_workload_active", return_value=True):
                terminal._send("Answer directly")
            rendered = output.getvalue()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        self.assertEqual(rendered.count("┌"), 1, repr(rendered))
        self.assertEqual(rendered.count("└"), 1, repr(rendered))

    def test_loaded_dashboard_sanitizes_far_future_expiry(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            terminal.provider.running_models = lambda: [{"name": "qwen3:8b", "size": 1,
                "size_vram": 1, "context_length": 8192,
                "expires_at": "2319-03-14T19:56:25.645390207Z"}]
            terminal._loaded()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        self.assertIn("untrusted provider timestamp", output.getvalue())

    def test_diagnostics_exposes_state_columns_and_constraints(self):
        from frontier.skills import SkillRegistry
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=output))
            terminal.skills = SkillRegistry([], state_path=Path(folder, "skills.json"))
            terminal.provider.health = lambda: True
            terminal.provider.list_models = lambda: []
            snap = type("R", (), {"gpu_name": "RTX", "gpu_utilization_percent": 0,
                "available_vram_gib": 7, "available_ram_gib": 20, "diagnostic": None})()
            with patch("frontier.terminal.collect_resource_snapshot", return_value=snap):
                terminal._diagnostics()
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()
        text = output.getvalue()
        for label in ("Installed", "Enabled", "Available", "Tested", "Failed / limitations", "not sandboxed"):
            self.assertIn(label.lower(), text.lower())

    def test_memory_and_conversation_survive_close_and_new_session(self):
        with tempfile.TemporaryDirectory() as folder:
            memory_path = Path(folder, "knowledge.sqlite3")
            history_path = Path(folder, "conversations.sqlite3")
            knowledge = LocalKnowledgeBase(memory_path)
            knowledge.remember("Preferred report units are metric.")
            knowledge.close()
            store = ConversationStore(history_path)
            conversation_id = store.create_conversation("continuity test")
            store.append_message(conversation_id, "user", "Use metric units.", "qwen3:8b")
            store.close()
            reopened = LocalKnowledgeBase(memory_path)
            recalled = reopened.recall("metric units")
            reopened.close()
            reopened_store = ConversationStore(history_path)
            messages = reopened_store.get_messages(conversation_id)
            reopened_store.close()
        self.assertEqual(recalled[0]["text"], "Preferred report units are metric.")
        self.assertEqual(messages[0].content, "Use metric units.")

    def test_tool_retry_policy_only_allows_idempotent_reads(self):
        self.assertTrue(tool_retry_allowed("read_file"))
        self.assertTrue(tool_retry_allowed("search_text"))
        self.assertFalse(tool_retry_allowed("run_python"))
        self.assertFalse(tool_retry_allowed("preview_write"))
        self.assertFalse(tool_retry_allowed("web_search"))

    def test_gpu_preload_guard_blocks_concurrent_or_busy_gpu_loads(self):
        from types import SimpleNamespace
        idle = SimpleNamespace(gpu_utilization_percent=0, available_vram_gib=7.0)
        busy = SimpleNamespace(gpu_utilization_percent=35, available_vram_gib=0.4)
        self.assertIn("already resident", gpu_preload_block_reason("qwen3:8b", [
            {"name": "qwen3:8b", "size_vram": 6_000_000_000}], idle).lower())
        self.assertIn("protected roblox", gpu_preload_block_reason("qwen2.5-coder:7b", [], idle,
                                                                    protected_workload=True).lower())
        self.assertIn("another gpu model", gpu_preload_block_reason("qwen2.5-coder:7b", [
            {"name": "qwen3:8b", "size_vram": 6_000_000_000}], idle).lower())
        self.assertIn("busy", gpu_preload_block_reason("qwen2.5-coder:7b", [], busy).lower())
        self.assertIsNone(gpu_preload_block_reason("qwen2.5-coder:7b", [], idle))

    def test_gpu_budget_accounts_for_model_weights_and_requested_context(self):
        from types import SimpleNamespace
        size = 5 * 1024 ** 3
        self.assertAlmostEqual(model_vram_requirement_gib(size, 8192), 6.25)
        self.assertAlmostEqual(model_vram_requirement_gib(size, 16384), 7.0)
        tight = SimpleNamespace(gpu_utilization_percent=2, available_vram_gib=6.0)
        enough = SimpleNamespace(gpu_utilization_percent=2, available_vram_gib=7.0)
        self.assertEqual(select_inference_options(8192, 512, tight,
                                                  model_size_bytes=size)["num_gpu"], 0)
        self.assertNotIn("num_gpu", select_inference_options(8192, 512, enough,
                                                              model_size_bytes=size))
        reason = gpu_preload_block_reason("large:local", [], tight,
                                          model_size_bytes=size, context=8192)
        self.assertIn("6.25 GiB", reason)

    def test_protected_workload_detection_blocks_roblox_even_when_idle(self):
        self.assertTrue(protected_workload_active(["RobloxPlayerBeta.exe", "Frontier.exe"]))
        self.assertFalse(protected_workload_active(["Frontier.exe", "chrome.exe"]))
        from types import SimpleNamespace
        idle = SimpleNamespace(gpu_utilization_percent=0, available_vram_gib=7.0)
        self.assertEqual(select_inference_options(8192, 512, idle, protected_workload=True), {
            "num_ctx": 8192, "num_predict": 512, "num_gpu": 0, "num_thread": 2})

    def test_live_request_uses_cpu_when_gpu_is_busy_or_headroom_unknown(self):
        from types import SimpleNamespace
        busy = SimpleNamespace(gpu_utilization_percent=35, available_vram_gib=0.4)
        idle = SimpleNamespace(gpu_utilization_percent=0, available_vram_gib=7.0)
        unknown = SimpleNamespace(gpu_utilization_percent=None, available_vram_gib=None)
        self.assertEqual(select_inference_options(8192, 512, busy), {
            "num_ctx": 8192, "num_predict": 512, "num_gpu": 0, "num_thread": 2})
        self.assertEqual(select_inference_options(8192, 512, unknown)["num_gpu"], 0)
        self.assertEqual(select_inference_options(8192, 512, idle), {
            "num_ctx": 8192, "num_predict": 512})

    def test_selected_loaded_gpu_runner_can_be_reused_without_loading_a_second_model(self):
        from types import SimpleNamespace
        tight = SimpleNamespace(gpu_utilization_percent=2, available_vram_gib=0.7)
        resident = [{"name": "qwen3:8b", "size_vram": 6_000_000_000, "context_length": 8192}]
        options = select_inference_options(8192, 512, tight, model="qwen3:8b",
                                           resident_models=resident)
        self.assertNotIn("num_gpu", options)
        self.assertEqual(select_inference_options(16384, 512, tight, model="qwen3:8b",
                                                   resident_models=resident)["num_gpu"], 0)
        concurrent = resident + [{"name": "other:7b", "size_vram": 2_000_000_000,
                                  "context_length": 8192}]
        self.assertEqual(select_inference_options(8192, 512, tight, model="qwen3:8b",
                                                   resident_models=concurrent)["num_gpu"], 0)

    def test_deep_mode_keeps_planning_private_and_shows_separate_final_answer(self):
        from types import SimpleNamespace
        class Provider:
            provider_name = "test-provider"
            def __init__(self): self.calls = []
            def stream_chat(self, model, messages, options=None, **kwargs):
                self.calls.append((options, kwargs.get("think")))
                index = len(self.calls)
                if index == 1:
                    yield StreamChunk(text="PRIVATE PLAN", done=True, done_reason="stop")
                elif index == 2:
                    yield StreamChunk(text="Visible answer.", done=True, done_reason="stop")
                else:
                    yield StreamChunk(text='{"verdict":"pass","issues":[]}', done=True)
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
            terminal.model = "qwen3:8b"
            terminal.models = [SimpleNamespace(name=terminal.model, capabilities=("thinking",))]
            terminal.mode = "deep"
            terminal.provider = Provider()
            with patch("frontier.terminal.collect_resource_snapshot", return_value=SimpleNamespace(
                    cpu_percent=2, available_ram_gib=10, gpu_name="RTX 4060",
                    gpu_utilization_percent=0, available_vram_gib=7)), \
                 patch("frontier.terminal.protected_workload_active", return_value=False):
                terminal._send("Explain a tricky edge case")
            self.assertEqual(terminal.provider.calls[0], ({"num_ctx": terminal.context, "num_predict": 768}, True))
            self.assertEqual(terminal.provider.calls[1], ({"num_ctx": terminal.context, "num_predict": 1024}, False))
            self.assertEqual(terminal.messages[-1]["content"], "Visible answer.")
            self.assertNotIn("PRIVATE PLAN", terminal.messages[-1]["content"])
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

    def test_blank_answer_gets_only_one_bounded_nonthinking_recovery(self):
        from types import SimpleNamespace
        class Provider:
            provider_name = "test-provider"
            def __init__(self): self.calls = []
            def stream_chat(self, model, messages, options=None, **kwargs):
                self.calls.append((options, kwargs.get("think")))
                if len(self.calls) == 1:
                    yield StreamChunk(done=True, done_reason="stop")
                else:
                    yield StreamChunk(text="Recovered answer.", done=True, done_reason="stop")
        with tempfile.TemporaryDirectory() as folder:
            terminal = FrontierTerminal(data_dir=folder, console=Console(file=io.StringIO()))
            terminal.model = "qwen3:8b"
            terminal.models = [SimpleNamespace(name=terminal.model, capabilities=())]
            terminal.mode = "fast"
            terminal.provider = Provider()
            with patch("frontier.terminal.collect_resource_snapshot", return_value=SimpleNamespace(
                    cpu_percent=2, available_ram_gib=10, gpu_name="RTX 4060",
                    gpu_utilization_percent=0, available_vram_gib=7)):
                terminal._send("Answer briefly")
            self.assertEqual(len(terminal.provider.calls), 2)
            self.assertFalse(terminal.provider.calls[1][1])
            self.assertEqual(terminal.messages[-1]["content"], "Recovered answer.")
            terminal.knowledge.close()
            terminal.vector_memory.close()
            terminal.store.close()

    def test_agent_retries_a_failed_read_once_then_returns_evidence(self):
        class Provider:
            def __init__(self): self.calls = 0
            def stream_chat(self, _model, messages, _options=None, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    yield StreamChunk(tool_calls=({"id": "read", "function": {
                        "name": "read_file", "arguments": {"path": "note.txt"}}},))
                else:
                    yield StreamChunk(text="Read completed.", done=True)
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "note.txt").write_text("evidence", encoding="utf-8")
            workspace = WorkspaceTools(folder)
            original = workspace.read_file
            calls = []
            def flaky(path, **kwargs):
                calls.append(path)
                if len(calls) == 1:
                    raise OSError("temporary read error")
                return original(path, **kwargs)
            workspace.read_file = flaky
            result = CodingAgent(Provider(), workspace).run(
                "selected", [{"role": "user", "content": "read note.txt"}],
                tool_names={"read_file"})
        self.assertEqual(len(calls), 2)
        self.assertEqual(result, "Read completed.")

    def test_agent_does_not_retry_python_after_execution_error(self):
        class Provider:
            def __init__(self): self.calls = 0
            def stream_chat(self, _model, _messages, _options=None, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    yield StreamChunk(tool_calls=({"id": "py", "function": {
                        "name": "run_python", "arguments": {"code": "print(1)"}}},))
                else:
                    yield StreamChunk(text="The Python tool failed.", done=True)
        with tempfile.TemporaryDirectory() as folder:
            workspace = WorkspaceTools(folder)
            calls = []
            def failing(_code, **_kwargs):
                calls.append(1)
                raise RuntimeError("execution failed")
            workspace.run_python = failing
            result = CodingAgent(Provider(), workspace).run(
                "selected", [{"role": "user", "content": "run code"}],
                approve_python=lambda _code: True, tool_names={"run_python"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(result, "The Python tool failed.")


if __name__ == "__main__":
    unittest.main()
