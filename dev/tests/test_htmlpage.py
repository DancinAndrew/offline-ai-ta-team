"""The HTML page of a hint: taking it out of a reply, the text a student can read on it, and the sandboxed frame."""

import unittest
from html.parser import HTMLParser

from ai_ta import htmlpage, outputcheck

PAGE = "<!DOCTYPE html>\n<html><head><style>p { color: red }</style></head><body><p>方向 [1]</p></body></html>"


class ExtractTest(unittest.TestCase):
    def test_the_page_in_a_fence(self):
        self.assertEqual(htmlpage.extract(f"好的：\n```html\n{PAGE}\n```\n希望有幫助"), PAGE)
        self.assertEqual(htmlpage.extract(f"~~~HTML\n{PAGE}\n~~~"), PAGE)

    def test_a_bare_page_without_a_fence(self):
        self.assertEqual(htmlpage.extract(f"\n{PAGE}\n"), PAGE)

    def test_a_fragment_in_a_fence_is_a_page(self):
        self.assertEqual(htmlpage.extract("```html\n<div>方向</div>\n```"), "<div>方向</div>")

    def test_no_page(self):
        for reply in ("", "只有文字", "```python\nprint(1)\n```", "```html\n\n```"):
            self.assertIsNone(htmlpage.extract(reply), reply)

    def test_a_page_that_was_cut_off_is_not_a_page(self):
        self.assertIsNone(htmlpage.extract("```html\n<!DOCTYPE html><html><body><p>方向"))
        self.assertIsNone(htmlpage.extract("<!DOCTYPE html><html><body><p>方向"))


class ReadableTextTest(unittest.TestCase):
    def test_style_script_and_title_are_not_readable(self):
        page = "<title>T</title><style>a = 1</style><script>b = 2</script><p>看這裡</p>"
        self.assertEqual(htmlpage.readable_text(page).split(), ["看這裡"])

    def test_code_elements_are_counted_like_code_in_a_reply(self):
        page = "<pre><code>" + "\n".join(f"x &lt; {i}" for i in range(12)) + "</code></pre>"
        self.assertEqual(outputcheck.check(htmlpage.readable_text(page)).code_lines, 12)

    def test_a_complete_function_in_pre_is_found(self):
        page = "<p>範例</p><pre>def f(x):\n    return x</pre>"
        self.assertTrue(outputcheck.check(htmlpage.readable_text(page)).full_definition)

    def test_code_lines_outside_code_elements_are_found_too(self):
        page = "".join(f"<div>a{i} = {i}</div>" for i in range(12)) + "import os<br>import re"
        self.assertEqual(outputcheck.check(htmlpage.readable_text(page)).code_lines, 14)

    def test_a_term_in_code_is_not_a_line_of_code(self):
        page = "".join(f"<p>看 <code>metric_{i}</code></p>" for i in range(12))
        self.assertEqual(outputcheck.check(htmlpage.readable_text(page)).code_lines, 0)

    def test_a_fence_inside_pre_does_not_hide_the_code(self):
        page = "<pre>```\n" + "\n".join(f"line {i}" for i in range(12)) + "\n```</pre>"
        self.assertTrue(outputcheck.check(htmlpage.readable_text(page)).blocked)


class FrameParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.frames = []

    def handle_starttag(self, tag, attrs):
        self.frames.append((tag, dict(attrs)))


class FrameTest(unittest.TestCase):
    def frame(self, page):
        parser = FrameParser()
        parser.feed(htmlpage.frame(page))
        self.assertEqual([tag for tag, _ in parser.frames], ["iframe"])   # the page cannot break out of srcdoc
        return parser.frames[0][1]

    def test_the_sandbox_allows_nothing(self):
        self.assertEqual(self.frame(PAGE)["sandbox"], "")

    def test_the_network_is_blocked_before_the_page_starts(self):
        source = self.frame(PAGE)["srcdoc"]
        self.assertIn("default-src 'none'", source)
        self.assertNotIn("script-src", source)
        self.assertLess(source.index("Content-Security-Policy"), source.index(PAGE))

    def test_quotes_in_the_page_stay_inside_srcdoc(self):
        page = '<p title="a">"></iframe><img src=x></p>'
        self.assertIn(page, self.frame(page)["srcdoc"])


if __name__ == "__main__":
    unittest.main()
