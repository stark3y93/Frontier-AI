import importlib.util
import unittest


class WebSearchTests(unittest.TestCase):
    def test_web_search_module_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec("frontier.websearch"))

    def test_search_result_parser_extracts_link_title_and_snippet(self):
        from frontier.websearch import parse_search_results

        html = """
        <div class="result">
          <a class="result__a" href="https://example.test/docs">Official docs</a>
          <a class="result__snippet">Supported API options and model loading.</a>
        </div>
        """
        results = parse_search_results(html, limit=3)
        self.assertEqual(results[0]["title"], "Official docs")
        self.assertEqual(results[0]["url"], "https://example.test/docs")
        self.assertIn("model loading", results[0]["snippet"])

    def test_parses_current_duckduckgo_lite_markup(self):
        from frontier.websearch import parse_search_results

        html = """<a class='result-link' href='//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdoc'>Guide</a>
        <td class='result-snippet'>A documented result.</td>"""
        rows = parse_search_results(html)
        self.assertEqual(rows[0]["url"], "https://example.com/doc")
        self.assertEqual(rows[0]["snippet"], "A documented result.")


if __name__ == "__main__":
    unittest.main()
