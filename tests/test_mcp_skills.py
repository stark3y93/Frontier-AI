import unittest
import hashlib

from frontier.mcp_bridge import declares_skills_extension, parse_mcp_skills, verify_mcp_skill_document


class MCPSkillsTests(unittest.TestCase):
    def test_extension_gate_accepts_current_and_legacy_capability_fields(self):
        from mcp import types
        current = types.ServerCapabilities.model_validate({"extensions": {"io.modelcontextprotocol/skills": {}}})
        legacy = types.ServerCapabilities(experimental={"io.modelcontextprotocol/skills": {}})
        self.assertTrue(declares_skills_extension(current))
        self.assertTrue(declares_skills_extension(legacy))
        self.assertFalse(declares_skills_extension(types.ServerCapabilities()))

    def test_extension_request_serializes_without_closed_sdk_union(self):
        from mcp import types
        request = types.Request(method="skills/list", params={})
        self.assertEqual(request.model_dump(mode="json"), {"method": "skills/list", "params": {}})

    def test_parses_only_well_formed_skill_list_entries(self):
        parsed = parse_mcp_skills({"skills": [
            {"uri": "skill://docs/SKILL.md", "name": "docs", "description": "Document work", "digest": "sha256:x"},
            {"uri": "bad", "name": "x"}, None,
        ]})
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["name"], "docs")

    def test_normalizes_stable_manifest_frontmatter_and_file_resources(self):
        parsed = parse_mcp_skills({"skills": [{
            "uri": "skill://docs/SKILL.md",
            "frontmatter": {"name": "docs", "description": "Document work"},
            "resources": [{"uri": "skill://docs/SKILL.md", "digest": "sha256:" + "a" * 64, "size": 10}],
        }]})
        self.assertEqual(parsed[0]["name"], "docs")
        self.assertEqual(parsed[0]["resources"][0]["size"], 10)

    def test_mcp_skill_text_requires_digest_size_and_exact_frontmatter(self):
        text = "---\nname: docs\ndescription: Document work\n---\nInstructions.\n"
        raw = text.encode("utf-8")
        entry = {"uri": "skill://docs/SKILL.md", "frontmatter": {
            "name": "docs", "description": "Document work"}, "resources": [{
            "uri": "skill://docs/SKILL.md", "digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
            "size": len(raw)}]}
        self.assertEqual(verify_mcp_skill_document(entry["uri"], text, entry), "Instructions.")
        tampered = dict(entry, resources=[dict(entry["resources"][0], size=len(raw) + 1)])
        with self.assertRaises(ValueError):
            verify_mcp_skill_document(entry["uri"], text, tampered)

    def test_invalid_mcp_skill_payload_returns_no_entries(self):
        self.assertEqual(parse_mcp_skills({"skills": "wrong"}), [])
        self.assertEqual(parse_mcp_skills(None), [])


if __name__ == "__main__":
    unittest.main()
