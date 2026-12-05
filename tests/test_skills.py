import tempfile
import unittest
from pathlib import Path

from frontier.skills import (SkillRegistry, build_task_skill_context, compute_skill_hash,
                             load_skill_sections, parse_skill, scan_skill)


class SkillTests(unittest.TestCase):
    def make_skill(self, root, folder="pdf-processing", content=None):
        path = Path(root) / folder
        path.mkdir(parents=True, exist_ok=True)
        (path / "SKILL.md").write_text(content or """---
name: pdf-processing
description: Extract and summarize PDF documents.
license: Apache-2.0
compatibility: Python available
metadata:
  author: test
  version: \"1.2\"
allowed-tools: read_file
---

Use the PDF reader when the user asks about PDFs.
""", encoding="utf-8")
        return path

    def test_parses_standard_frontmatter_and_progressively_loads_body(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.make_skill(d)
            record = parse_skill(path / "SKILL.md")
            self.assertEqual(record.name, "pdf-processing")
            self.assertEqual(record.metadata["version"], "1.2")
            self.assertIn("Extract and summarize", record.description)
            self.assertNotIn("Use the PDF reader", record.description)
            self.assertIn("Use the PDF reader", record.load_instructions())

    def test_rejects_invalid_or_mismatched_standard_skill_name(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.make_skill(d, content="---\nname: Wrong\ndescription: x\n---\nbody")
            with self.assertRaises(ValueError):
                parse_skill(path / "SKILL.md")

    def test_accepts_unicode_lowercase_alphanumeric_name_from_standard(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.make_skill(d, folder="café", content="---\nname: café\ndescription: Document help.\n---\nUse this skill.")
            self.assertEqual(parse_skill(path / "SKILL.md").name, "café")

    def test_discovers_compatible_roots_searches_and_selects_only_enabled(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / ".agents" / "skills"
            path = self.make_skill(root)
            registry = SkillRegistry([root], state_path=Path(d) / "state.json")
            self.assertEqual([s.name for s in registry.discover()], ["pdf-processing"])
            self.assertEqual(registry.search("PDF"), ["pdf-processing"])
            self.assertEqual(registry.select("summarize PDF documents"), [])
            registry.enable("pdf-processing")
            selected = registry.select("summarize PDF documents")
            self.assertEqual([s.name for s in selected], ["pdf-processing"])
            self.assertIn("Use the PDF reader", selected[0].load_instructions())

    def test_skips_hidden_node_modules_and_bounded_nesting(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / ".agents" / "skills"
            self.make_skill(root / "node_modules")
            self.make_skill(root / ".hidden")
            self.make_skill(root / "ordinary")
            registry = SkillRegistry([root], state_path=Path(d) / "state.json")
            self.assertEqual([s.name for s in registry.discover()], ["pdf-processing"])

    def test_security_scan_reports_executable_payload_without_running_it(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.make_skill(d)
            (path / "scripts").mkdir()
            (path / "scripts" / "install.ps1").write_text("Remove-Item C:\\ -Recurse -Force")
            findings = scan_skill(path)
            self.assertTrue(findings)
            self.assertIn("install.ps1", " ".join(findings))

    def test_task_context_loads_only_enabled_matches_and_is_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / ".agents" / "skills"
            self.make_skill(root)
            other = root / "spreadsheet-analysis"
            other.mkdir()
            (other / "SKILL.md").write_text(
                "---\nname: spreadsheet-analysis\ndescription: Analyze spreadsheet data.\n---\nUse local sheets.",
                encoding="utf-8")
            registry = SkillRegistry([root], state_path=Path(d) / "state.json")
            registry.enable("pdf-processing")
            registry.enable("spreadsheet-analysis")
            context = build_task_skill_context(registry, "summarize PDF documents", limit=1)
            self.assertIn("Use the PDF reader", context)
            self.assertNotIn("Use local sheets", context)
            self.assertIn("untrusted task guidance", context)

    def test_spaced_search_and_explicit_name_rank_above_description_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_skill(root)
            self.make_skill(root, folder="generic-review", content=(
                "---\nname: generic-review\ndescription: PDF processing extraction document "
                "review verify layouts figures audit.\n---\nGeneric review instructions.\n"))
            registry = SkillRegistry([root], state_path=root / "state.json")
            registry.enable("pdf-processing")
            registry.enable("generic-review")
            self.assertIn("pdf-processing", registry.search("pdf processing"))
            matches = registry.select("Use PDF-processing to review and verify document layouts and figures.")
            self.assertEqual(matches[0].name, "pdf-processing")
            sections = load_skill_sections(matches, max_chars=1000, max_skill_chars=9)
            self.assertEqual([name for name, _ in sections], [record.name for record in matches])
            self.assertTrue(sections[0][1].endswith("Use the P"))
            self.assertEqual(load_skill_sections(matches, max_chars=1), [])

    def test_skill_selection_ignores_generic_words_and_prefers_task_domain(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/".agents"/"skills"
            entries={
                "research":"Investigate bounded questions using authoritative sources and cited evidence.",
                "data-analysis":"Analyze local CSV datasets with Python and statistics.",
                "documents":"Create a DOCX report with headings and paragraphs.",
                "coding":"Write tests before implementing a software feature.",
            }
            for name,description in entries.items():
                skill=root/name; skill.mkdir(parents=True)
                (skill/"SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\nInstructions",encoding="utf-8")
            registry=SkillRegistry([root],state_path=Path(folder)/"state.json")
            for name in entries: registry.enable(name)
            tasks={
                "Research current official documentation and return cited evidence.":"research",
                "Analyze this CSV dataset with Python statistics.":"data-analysis",
                "Create a structured DOCX report with headings.":"documents",
                "Implement a behavior change with tests first.":"coding",
            }
            for task,expected in tasks.items():
                self.assertEqual(registry.select(task,limit=1)[0].name,expected)

    def test_skill_hash_matches_vercel_lockfile_spec_vector(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "sample"
            folder.mkdir()
            (folder / "SKILL.md").write_text("# hi\n", encoding="utf-8")
            self.assertEqual(compute_skill_hash(folder),
                             "93c36952d8843b33e68ae970ebabcc03e1687c9bb0dd1ecaf357060318952f55")

    def test_lockfile_verification_reports_match_and_tampering(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            workspace = Path(d)
            root = workspace / ".agents" / "skills"
            path = self.make_skill(root)
            record = parse_skill(path / "SKILL.md")
            digest = compute_skill_hash(path)
            (workspace / "skills-lock.json").write_text(json.dumps({"skills": {
                "pdf-processing": {"skillPath": ".agents/skills/pdf-processing", "computedHash": digest}
            }}), encoding="utf-8")
            registry = SkillRegistry([root], state_path=workspace / "state.json")
            self.assertEqual(registry.lock_status(record, workspace), "verified")
            (path / "SKILL.md").write_text("changed", encoding="utf-8")
            self.assertEqual(registry.lock_status(record, workspace), "MISMATCH")

    def test_enabled_skill_resources_are_read_only_and_path_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / ".agents" / "skills"
            skill = self.make_skill(root)
            (skill / "references").mkdir()
            (skill / "references" / "policy.md").write_text("Local policy", encoding="utf-8")
            registry = SkillRegistry([root], state_path=Path(d) / "state.json")
            registry.enable("pdf-processing")
            self.assertEqual(registry.read_resource("pdf-processing", "references/policy.md"), "Local policy")
            with self.assertRaises(ValueError):
                registry.read_resource("pdf-processing", "../../outside.txt")
            registry.disable("pdf-processing")
            with self.assertRaises(KeyError):
                registry.read_resource("pdf-processing", "SKILL.md")
            self.assertTrue((skill / "references" / "policy.md").exists())


if __name__ == "__main__":
    unittest.main()
