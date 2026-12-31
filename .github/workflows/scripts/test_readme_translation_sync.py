"""The README translation sync opens a translation only when it passes the
checks and keeps its meaning, and never shows a token."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock

import yaml

import readme_translation_sync as sync

REPO = pathlib.Path(__file__).resolve().parents[3]
WORKFLOW = REPO / ".github/workflows/readme-translation-sync.yml"
ZH = sync.LANGUAGES["zh"]

ENGLISH = """\
<p align="center">
  <a href="https://platform.agpt.co/signup?utm_source=github&amp;utm_campaign=autogpt_readme&amp;utm_content=hero">
    <img src="docs/hero.webp" alt="AutoGPT: Your ambition. An AI team behind it." width="100%" />
  </a>
</p>

<h1 align="center">AutoGPT — Your team of AI Experts</h1>

<!-- Keep these links. -->
<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">简体中文</a> ·
  <a href="https://zdoc.app/de/Significant-Gravitas/AutoGPT">Deutsch</a>
</p>

<p align="center">
  <a href="#self-host-autogpt">Self-host</a> · <a href="#license">License</a>
</p>

## See the team at work

One launch brief to Otto. Maria prepares the article, and Max researches prospects.

https://github.com/user-attachments/assets/83cddd83

[Sign up for a trial](https://platform.agpt.co/signup?utm_campaign=autogpt_readme&utm_content=demo)

## Self-host AutoGPT

The quickest way to self-host is the image on Docker Hub, [`significantgravitas/autogpt`](https://hub.docker.com/r/significantgravitas/autogpt):

```bash
docker run -d --name autogpt significantgravitas/autogpt:latest
```

## License

| Component | License | What it means |
|---|---|---|
| `autogpt_platform/` | [Polyform Shield](https://polyformproject.org/licenses/shield/1.0.0) | Free for personal and internal business use |
| `classic/` and everything else | [MIT](LICENSE) | Permissive open-source use |
"""

CHINESE = """\
<p align="center">
  <a href="https://platform.agpt.co/signup?utm_source=github&amp;utm_campaign=autogpt_readme_zh&amp;utm_content=hero">
    <img src="docs/hero.webp" alt="AutoGPT：你的抱负。背后有一支 AI 团队。" width="100%" />
  </a>
</p>

<h1 align="center">AutoGPT — 你的 AI 专家团队</h1>

<!-- Keep these links. -->
<p align="center">
  <a href="README.md">English</a> ·
  <b>简体中文</b> ·
  <a href="https://zdoc.app/de/Significant-Gravitas/AutoGPT">Deutsch</a>
</p>

<p align="center">
  <a href="#自托管-autogpt">自托管</a> · <a href="#许可证">许可证</a>
</p>

## 看看团队如何工作

一份发布简报交给 Otto。Maria 准备文章，Max 调研潜在客户。

https://github.com/user-attachments/assets/83cddd83

[注册试用](https://platform.agpt.co/signup?utm_campaign=autogpt_readme_zh&utm_content=demo)

## 自托管 AutoGPT

自托管最快的方式是 Docker Hub 上的镜像 [`significantgravitas/autogpt`](https://hub.docker.com/r/significantgravitas/autogpt)：

```bash
docker run -d --name autogpt significantgravitas/autogpt:latest
```

## 许可证

| 组件 | 许可证 | 含义 |
|---|---|---|
| `autogpt_platform/` | [Polyform Shield](https://polyformproject.org/licenses/shield/1.0.0) | 个人使用和企业内部使用免费 |
| `classic/` 及其他所有内容 | [MIT](LICENSE) | 按宽松的开源条款使用 |
"""

GLOSSARY = """\
# Glossary

Text around the table is ignored.

| English | 简体中文 |
| --- | --- |
| AutoGPT — Your team of AI Experts | AutoGPT — 你的 AI 专家团队 |
| See the team at work | 看看团队如何工作 |
| Sign up for a trial | 注册试用 |
| License | 许可证 |
"""

# README.md before its last change: the demo paragraph had one sentence.
OLD_ENGLISH = ENGLISH.replace(", and Max researches prospects.", ".")

TOKEN = "sk-ant-oat01-test-access-token"

RATE_LIMITED = {
    "type": "error",
    "error": {"type": "rate_limit_error", "message": "Rate limited"},
}


def terms() -> list:
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder, "glossary.md")
        path.write_text(GLOSSARY, encoding="utf-8")
        return sync.load_glossary(path)


def problems(translation: str) -> list:
    return sync.check_translation(ENGLISH, translation, ZH, terms())


class Checks(unittest.TestCase):
    def assertProblem(self, translation: str, *fragments: str) -> None:
        found = problems(translation)
        for fragment in fragments:
            self.assertTrue(
                any(fragment in problem for problem in found),
                f"no problem mentions {fragment!r}: {found}",
            )

    def test_a_faithful_translation_passes(self) -> None:
        self.assertEqual(problems(CHINESE), [])

    def test_a_windows_checkout_passes_too(self) -> None:
        self.assertEqual(
            sync.check_translation(
                ENGLISH.replace("\n", "\r\n"),
                CHINESE.replace("\n", "\r\n"),
                ZH,
                terms(),
            ),
            [],
        )

    def test_links_must_match(self) -> None:
        self.assertProblem(
            CHINESE.replace("[MIT](LICENSE)", "MIT"),
            "Link in README.md but not in the translation: LICENSE",
        )
        self.assertProblem(
            CHINESE.replace("一份发布简报", "访问 https://example.com 一份发布简报"),
            "Link in the translation but not in README.md: https://example.com",
        )
        self.assertProblem(
            CHINESE.replace(
                "Max 调研潜在客户。", "Max 调研潜在客户，联系 sales@example.com。"
            ),
            "mailto:sales@example.com",
        )

    def test_links_carry_the_translations_campaign(self) -> None:
        self.assertProblem(
            CHINESE.replace(
                "utm_campaign=autogpt_readme_zh&utm_content=demo",
                "utm_campaign=autogpt_readme&utm_content=demo",
            ),
            "utm_campaign=autogpt_readme_zh&utm_content=demo",
        )

    def test_the_language_list_links_to_readme_md(self) -> None:
        self.assertProblem(
            CHINESE.replace(
                '<a href="README.md">English</a>', '<a href="README.en.md">English</a>'
            ),
            "Link in README.md but not in the translation: README.md",
        )

    def test_links_on_the_page_reach_the_translated_heading(self) -> None:
        self.assertProblem(
            CHINESE.replace('href="#许可证"', 'href="#自托管-autogpt"'),
            'Links to headings in "许可证": the translation\'s reach "自托管 AutoGPT", '
            'README.md\'s "License".',
        )
        self.assertProblem(
            CHINESE.replace('href="#许可证"', 'href="#license"'),
            "Links to no heading on the page: #license",
        )

    def test_swapped_links_on_the_page_are_found(self) -> None:
        # Each still reaches a heading, and each heading is still reached once.
        self.assertProblem(
            CHINESE.replace(
                '<a href="#自托管-autogpt">自托管</a> · <a href="#许可证">许可证</a>',
                '<a href="#许可证">自托管</a> · <a href="#自托管-autogpt">许可证</a>',
            ),
            'Links to headings in "自托管": the translation\'s reach "许可证", '
            'README.md\'s "Self-host AutoGPT".',
            'Links to headings in "许可证": the translation\'s reach "自托管 AutoGPT", '
            'README.md\'s "License".',
        )

    def test_links_on_the_page_can_move_within_a_sentence(self) -> None:
        # Chinese can put a clause first, and its link with it.
        english = ENGLISH.replace(
            "## License\n",
            "Read [the license](#license) before you [self-host](#self-host-autogpt).\n\n"
            "## License\n",
        )
        chinese = CHINESE.replace(
            "## 许可证\n",
            "在[自托管](#自托管-autogpt)之前，请阅读[许可证](#许可证)。\n\n## 许可证\n",
        )
        self.assertEqual(sync.check_translation(english, chinese, ZH, terms()), [])
        # When the links aren't in the same places, the page is compared whole.
        self.assertEqual(
            problems(CHINESE.replace("自托管</a> · <a", "自托管</a>、<a")), []
        )

    def test_a_reference_links_definition_reaches_its_heading(self) -> None:
        # [name]: #heading is in no place, so the page as a whole counts it.
        english = ENGLISH.replace(
            "## License\n",
            "Read [the terms][terms] before you [self-host](#self-host-autogpt).\n\n"
            "[terms]: #license\n\n## License\n",
        )
        chinese = CHINESE.replace(
            "## 许可证\n",
            "在[自托管](#自托管-autogpt)之前，请阅读[条款][terms]。\n\n"
            "[terms]: #许可证\n\n## 许可证\n",
        )
        self.assertEqual(sync.check_translation(english, chinese, ZH, terms()), [])
        self.assertIn(
            'No link reaches the heading "许可证", as README.md\'s link reaches "License".',
            sync.check_translation(
                english,
                chinese.replace("[terms]: #许可证", "[terms]: #自托管-autogpt"),
                ZH,
                terms(),
            ),
        )

    def test_images_must_match(self) -> None:
        self.assertProblem(
            CHINESE.replace(
                'src="docs/hero.webp"', 'src="https://example.com/pixel.gif"'
            ),
            "Image in the translation but not in README.md: https://example.com/pixel.gif",
        )

    def test_code_is_copied_exactly(self) -> None:
        self.assertProblem(
            CHINESE.replace("--name autogpt", "--name 自动"),
            "Code block 1 differs",
        )
        self.assertProblem(
            CHINESE.replace("`classic/` 及其", "`经典/` 及其"),
            "Inline code in README.md but not in the translation: classic/",
        )

    def test_inline_code_keeps_its_spaces(self) -> None:
        # These two commands print different things.
        english = ENGLISH.replace("`classic/`", "`printf 'a  b'`")
        self.assertIn(
            "Inline code in README.md but not in the translation: printf 'a  b'",
            sync.check_translation(
                english, CHINESE.replace("`classic/`", "`printf 'a b'`"), ZH, terms()
            ),
        )
        self.assertEqual(
            sync.check_translation(
                english, CHINESE.replace("`classic/`", "`printf 'a  b'`"), ZH, terms()
            ),
            [],
        )
        # A line break in it is a space, so rewrapping a paragraph changes
        # nothing, and one space comes off each end when both have one.
        self.assertEqual(
            sync.parse("Run `printf\n  'a  b'` now.").code_spans, ["printf 'a  b'"]
        )
        self.assertEqual(sync.parse("Type `` `x` `` here.").code_spans, ["`x`"])

    def test_headings_keep_their_number_and_levels(self) -> None:
        self.assertProblem(
            CHINESE.replace("## 自托管 AutoGPT", "### 自托管 AutoGPT"),
            "Headings: README.md has h1 h2 h2 h2, the translation h1 h2 h3 h2",
        )
        self.assertProblem(CHINESE.replace("## 看看团队如何工作\n", ""), "Headings")

    def test_tables_keep_their_rows_and_cells(self) -> None:
        # Without the row under its header, GitHub shows no table, though all
        # its links, code and wording are still there.
        self.assertProblem(
            CHINESE.replace("|---|---|---|\n", ""),
            "Table 1 isn't laid out as README.md's: the translation's rows are "
            "3 cells, 3 cells, 3 cells; README.md's are 3 cells, ---|---|---, "
            "3 cells, 3 cells.",
        )
        self.assertProblem(
            CHINESE.replace("| 组件 | 许可证 | 含义 |", "| 组件 | 许可证 含义 |"),
            "Table 1 isn't laid out as README.md's",
        )
        # The cells' text can change, and so can the spacing of the row under
        # the header.
        self.assertEqual(
            problems(CHINESE.replace("|---|---|---|", "| --- | --- | --- |")), []
        )

    def test_a_table_needs_no_pipes_at_its_ends(self) -> None:
        # GitHub shows the same table without the pipe at each end of a row.
        start = CHINESE.index("| 组件")
        rows = CHINESE[start:].rstrip("\n").split("\n")
        pipeless = CHINESE[:start] + "\n".join(r.strip("|").strip() for r in rows)
        self.assertEqual(problems(pipeless + "\n"), [])
        # Without the row under its header, it still isn't a table.
        self.assertProblem(
            pipeless.replace("---|---|---\n", "") + "\n",
            "README.md has 1 tables, the translation 0.",
        )

    def test_html_tags_and_comments_must_match(self) -> None:
        self.assertProblem(
            CHINESE.replace("一份发布简报", "<details>隐藏</details>一份发布简报"),
            "HTML tag in the translation but not in README.md: <details>",
        )
        self.assertProblem(
            CHINESE.replace("<!-- Keep these links. -->", "<!-- 保留这些链接。 -->"),
            "HTML comment in README.md but not in the translation",
        )

    def test_open_source_only_where_readme_says_it_of_classic(self) -> None:
        self.assertProblem(
            CHINESE.replace(
                "个人使用和企业内部使用免费", "开源，个人使用和企业内部使用免费"
            ),
            "isn't about Classic or MIT-licensed code",
            '"Open source" appears 2 times',
        )
        self.assertProblem(
            CHINESE.replace("一份发布简报", "这个开放源代码平台的一份发布简报"),
            "isn't about Classic or MIT-licensed code",
        )
        self.assertProblem(
            CHINESE.replace("一份发布简报", "open source 平台的一份发布简报"),
            "isn't about Classic or MIT-licensed code",
        )

    def test_glossary_wording_is_kept(self) -> None:
        self.assertProblem(
            CHINESE.replace("## 看看团队如何工作", "## 看看团队在做什么"),
            'Glossary: README.md has "See the team at work" 1 time(s)',
        )
        # The phrase can sit inside a link or a table header; each one counts.
        self.assertProblem(
            CHINESE.replace("| 组件 | 许可证 | 含义 |", "| 组件 | 授权 | 含义 |"),
            '"License" 2 time(s) under the heading "License"',
        )

    def test_glossary_wording_is_under_the_same_heading(self) -> None:
        # The approved wording under another heading doesn't make up for the
        # heading that has a synonym instead.
        self.assertProblem(
            CHINESE.replace("## 看看团队如何工作", "## 团队在工作").replace(
                "自托管最快的方式", "看看团队如何工作。自托管最快的方式"
            ),
            'Glossary: README.md has "See the team at work" 1 time(s) under the '
            'heading "See the team at work", so the translation needs "看看团队如何工作" '
            "as often there; it has it 0 time(s).",
        )

    def test_no_english_sentence_is_left_untranslated(self) -> None:
        self.assertProblem(
            CHINESE.replace(
                "Maria 准备文章，Max 调研潜在客户。",
                "Maria prepares the article, and Max researches prospects.",
            ),
            'Left in English: "Maria prepares the article, and Max researches prospects."',
        )

    def test_a_short_sentence_left_in_english_is_found(self) -> None:
        # Under six words, but a sentence: it ends in a full stop and has a
        # word in lowercase, as names don't.
        self.assertProblem(
            CHINESE.replace("一份发布简报交给 Otto。", "One launch brief to Otto. "),
            'Left in English: "One launch brief to Otto."',
        )

    def test_short_names_in_english_are_fine(self) -> None:
        # Names, the Classic heading and short phrases stay in English, and so
        # does a name with a full stop in it.
        self.assertEqual(
            problems(CHINESE.replace("Docker Hub 上的镜像", "Docker Hub image")), []
        )
        self.assertEqual(
            sync.check_translation(
                ENGLISH.replace(
                    "researches prospects.",
                    "researches prospects. Example Ltd. makes AutoGPT.",
                ),
                CHINESE.replace(
                    "调研潜在客户。", "调研潜在客户。AutoGPT 由 Example Ltd. 开发。"
                ),
                ZH,
                terms(),
            ),
            [],
        )

    def test_inline_code_can_read_as_english(self) -> None:
        # Inline code is copied as it is, even a sentence or six words of it.
        # The same sentence in prose is still left in English.
        english = ENGLISH.replace(
            "## License\n",
            "Ask Otto in the chat:\n\n- `Create an account.`\n"
            "- `Draft the launch brief for next week`\n\n## License\n",
        )
        chinese = CHINESE.replace(
            "## 许可证\n",
            "在聊天中问 Otto：\n\n- `Create an account.`\n"
            "- `Draft the launch brief for next week`\n\n## 许可证\n",
        )
        self.assertEqual(sync.check_translation(english, chinese, ZH, terms()), [])
        self.assertIn(
            'Left in English: "Create an account."',
            sync.check_translation(
                english.replace("Ask Otto", "Create an account. Ask Otto"),
                chinese.replace("在聊天中问", "Create an account. 在聊天中问"),
                ZH,
                terms(),
            ),
        )


class Slugs(unittest.TestCase):
    def test_github_slugs(self) -> None:
        self.assertEqual(sync.github_slug("Self-host AutoGPT"), "self-host-autogpt")
        self.assertEqual(
            sync.github_slug("AutoGPT — Your team of AI Experts"),
            "autogpt--your-team-of-ai-experts",
        )
        self.assertEqual(
            sync.github_slug("One conversation. The right expertise."),
            "one-conversation-the-right-expertise",
        )
        self.assertEqual(sync.github_slug("自托管 AutoGPT"), "自托管-autogpt")
        self.assertEqual(sync.github_slug("一次对话，对口的专长"), "一次对话对口的专长")
        self.assertEqual(
            sync.heading_slugs([(2, "FAQ"), (2, "FAQ"), (2, "FAQ")]),
            ["faq", "faq-1", "faq-2"],
        )

    def test_numbered_headings_and_duplicates_get_distinct_anchors(self) -> None:
        self.assertEqual(
            sync.heading_slugs([(2, "FAQ"), (2, "FAQ 1"), (2, "FAQ")]),
            ["faq", "faq-1", "faq-2"],
        )
        self.assertEqual(
            sync.heading_slugs([(2, "FAQ"), (2, "FAQ"), (2, "FAQ 1")]),
            ["faq", "faq-1", "faq-1-1"],
        )


class Source(unittest.TestCase):
    def test_blob_id_is_gits(self) -> None:
        # git hash-object on a file holding "hello\n".
        self.assertEqual(
            sync.blob_id("hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a"
        )
        self.assertEqual(sync.blob_id("hello\r\n"), sync.blob_id("hello\n"))

    def test_source_comment_round_trip(self) -> None:
        blob = sync.blob_id(ENGLISH)
        text = sync.source_comment(blob) + CHINESE
        self.assertEqual(sync.split_source(text), (blob, CHINESE))
        self.assertEqual(sync.split_source(CHINESE), (None, CHINESE))

    def test_read_blob_reads_gits_copy(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(["git", "init", "-q", folder], check=True)
            blob = (
                subprocess.run(
                    ["git", "-C", folder, "hash-object", "-w", "--stdin"],
                    input=OLD_ENGLISH.encode("utf-8"),
                    capture_output=True,
                    check=True,
                )
                .stdout.decode()
                .strip()
            )
            self.assertEqual(blob, sync.blob_id(OLD_ENGLISH))
            self.assertEqual(sync.read_blob(pathlib.Path(folder), blob), OLD_ENGLISH)
            self.assertIsNone(sync.read_blob(pathlib.Path(folder), "0" * 40))
            self.assertIsNone(sync.read_blob(pathlib.Path(folder), "--help"))


class Glossary(unittest.TestCase):
    def load(self, text: str) -> list:
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder, "glossary.md")
            path.write_text(text, encoding="utf-8")
            return sync.load_glossary(path)

    def test_rows_after_the_header(self) -> None:
        self.assertEqual(
            self.load(GLOSSARY)[:2],
            [
                sync.Term(
                    "AutoGPT — Your team of AI Experts", "AutoGPT — 你的 AI 专家团队"
                ),
                sync.Term("See the team at work", "看看团队如何工作"),
            ],
        )

    def test_broken_rows_are_refused(self) -> None:
        for text in (
            GLOSSARY + "| One cell only |\n",
            GLOSSARY + "| A | B | C |\n",
            GLOSSARY + "| License | 执照 |\n",
            "| English | 简体中文 |\n| --- | --- |\n",
        ):
            with self.assertRaises(sync.SyncError, msg=text):
                self.load(text)

    def test_the_repositorys_glossaries_load(self) -> None:
        for language in sync.LANGUAGES.values():
            with self.subTest(language=language.code):
                self.assertTrue(sync.load_glossary(REPO / language.glossary))


def sse(
    text: str, stop_reason: str = "end_turn", stop_details: dict | None = None
) -> list:
    """A streamed Messages answer, as the API sends it."""
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": sync.MODEL,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 1000, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "c2ln"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": text[: len(text) // 2]},
        },
        {"type": "ping"},
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": text[len(text) // 2 :]},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "stop_details": stop_details,
            },
            "usage": {"output_tokens": 500},
        },
        {"type": "message_stop"},
    ]
    lines = []
    for event in events:
        lines += [
            f"event: {event['type']}\n".encode(),
            f"data: {json.dumps(event)}\n".encode(),
            b"\n",
        ]
    return lines


class Stream(unittest.TestCase):
    def test_a_streamed_answer_is_assembled(self) -> None:
        message = sync.assemble(sse("<readme>\n你好\n</readme>"))
        self.assertEqual(message["stop_reason"], "end_turn")
        self.assertEqual(
            [block["type"] for block in message["content"]], ["thinking", "text"]
        )
        self.assertEqual(message["content"][1]["text"], "<readme>\n你好\n</readme>")
        self.assertEqual(message["usage"], {"input_tokens": 1000, "output_tokens": 500})

    def test_an_error_event_or_a_cut_stream_raises(self) -> None:
        error = [
            b"event: error\n",
            b'data: {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}\n',
            b"\n",
        ]
        with self.assertRaises(sync.StreamError):
            sync.assemble(sse("x")[:9] + error)
        with self.assertRaises(sync.StreamError):
            sync.assemble(sse("x")[:15])

    def test_a_stream_ends_with_message_stop(self) -> None:
        # Without message_stop, its last event, the stream broke off, even
        # after message_delta said end_turn.
        whole = sse(json.dumps({"differences": []}))
        self.assertEqual(sync.assemble(whole)["stop_reason"], "end_turn")
        with self.assertRaises(sync.StreamError) as raised:
            sync.assemble(whole[:-3])
        self.assertEqual(raised.exception.error["type"], "api_error")

    def test_an_event_cut_before_its_blank_line_is_dropped(self) -> None:
        # message_stop without the blank line that ends it, or cut off in its
        # data: the reply broke off, so it's tried again.
        whole = sse(json.dumps({"differences": []}))
        for cut in (whole[:-1], whole[:-2] + [b'data: {"type": "mess']):
            with self.subTest(last_line=cut[-1]):
                with self.assertRaises(sync.StreamError) as raised:
                    sync.assemble(cut)
                self.assertEqual(raised.exception.error["type"], "api_error")


class FakeApi:
    """Stands in for the Claude API's streamed Messages calls."""

    def __init__(self, translation: str = CHINESE, differences: list | None = None):
        self.replies = {
            "translate": sse(f"<readme>\n{translation}</readme>"),
            "back": sse("<english>\nThe same README in English.\n</english>"),
            "compare": sse(json.dumps({"differences": differences or []})),
        }
        # Errors to raise, in order, before a call of that kind gets its reply.
        self.failures = {"translate": [], "back": [], "compare": []}
        self.requests = []
        # The seconds waited before each try again.
        self.waits = []

    @staticmethod
    def kind(body: dict) -> str:
        if body["system"].startswith("You keep"):
            return "translate"
        return "back" if body["system"].startswith("Translate this") else "compare"

    def stream_lines(self, url, body, headers, timeout):
        self.requests.append({"url": url, "body": body, "headers": headers})
        kind = self.kind(body)
        if self.failures[kind]:
            raise self.failures[kind].pop(0)
        reply = self.replies[kind]
        if isinstance(reply, Exception):
            raise reply
        return reply


class Workspace:
    """A checkout with README.md, its translation and the glossary."""

    def __init__(self, folder: str, translation: str | None, source: str | None):
        self.root = pathlib.Path(folder, "repo")
        self.out = pathlib.Path(folder, "out")
        self.output = pathlib.Path(folder, "github_output")
        self.summary = pathlib.Path(folder, "step_summary")
        (self.root / ".github/readme-translations").mkdir(parents=True)
        (self.root / "README.md").write_text(ENGLISH, encoding="utf-8")
        (self.root / ZH.glossary).write_text(GLOSSARY, encoding="utf-8")
        if translation is not None:
            comment = sync.source_comment(sync.blob_id(source)) if source else ""
            (self.root / ZH.path).write_text(comment + translation, encoding="utf-8")
        self.output.write_text("", encoding="utf-8")
        self.summary.write_text("", encoding="utf-8")

    def outputs(self) -> str:
        return self.output.read_text(encoding="utf-8")


@contextlib.contextmanager
def running(
    workspace: Workspace,
    api: FakeApi,
    *,
    actions: bool = False,
    environ: dict | None = None,
):
    """Run with the fake API, this workspace's GitHub files, and the old README.md in git."""
    values = {
        "ANTHROPIC_AUTH_TOKEN": TOKEN,
        "GITHUB_OUTPUT": str(workspace.output),
        "GITHUB_STEP_SUMMARY": str(workspace.summary),
        **(environ or {}),
    }
    with unittest.mock.patch.dict(os.environ, values), unittest.mock.patch.object(
        sync, "stream_lines", api.stream_lines
    ), unittest.mock.patch.object(
        sync,
        "read_blob",
        lambda root, blob: OLD_ENGLISH if blob == sync.blob_id(OLD_ENGLISH) else None,
    ), unittest.mock.patch.object(
        sync.time, "sleep", api.waits.append
    ):
        if actions:
            os.environ["GITHUB_ACTIONS"] = "true"
        else:
            os.environ.pop("GITHUB_ACTIONS", None)
        yield


def run(argv: list) -> tuple:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = sync.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class Translate(unittest.TestCase):
    def translate(self, workspace: Workspace, api: FakeApi, **kwargs) -> tuple:
        with running(workspace, api, **kwargs):
            return run(
                [
                    "translate",
                    "--root",
                    str(workspace.root),
                    "--out",
                    str(workspace.out),
                ]
            )

    def test_a_translation_behind_readme_is_updated_and_checked(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(
                folder, CHINESE.replace("，Max 调研潜在客户", ""), source=OLD_ENGLISH
            )
            api = FakeApi()
            code, stdout, stderr = self.translate(workspace, api)
            self.assertEqual(code, 0, stderr)
            written = (workspace.out / ZH.path).read_text(encoding="utf-8")
            self.assertEqual(
                written, sync.source_comment(sync.blob_id(ENGLISH)) + CHINESE
            )
            self.assertIn("changed=true", workspace.outputs())

            # Translate, translate back, compare.
            self.assertEqual(len(api.requests), 3)
            for request in api.requests:
                self.assertEqual(
                    request["url"], "https://api.anthropic.com/v1/messages"
                )
                self.assertEqual(request["headers"]["authorization"], f"Bearer {TOKEN}")
                self.assertEqual(request["headers"]["anthropic-version"], "2026-10-21")
                body = request["body"]
                self.assertEqual(body["model"], "claude-fable-5-2")
                self.assertTrue(body["stream"])
                self.assertLessEqual(body["max_tokens"], 32000)
                for absent in (
                    "tools",
                    "tool_choice",
                    "temperature",
                    "top_p",
                    "top_k",
                    "mcp_servers",
                    "fallbacks",
                ):
                    self.assertNotIn(absent, body)
            translate_request = api.requests[0]["body"]["messages"][0]["content"]
            self.assertIn(
                "-One launch brief to Otto. Maria prepares the article.",
                translate_request,
            )
            self.assertIn(
                "+One launch brief to Otto. Maria prepares the article, and Max researches prospects.",
                translate_request,
            )
            self.assertIn("See the team at work → 看看团队如何工作", translate_request)
            # The back-translation is made without README.md.
            self.assertNotIn(
                "Maria prepares", api.requests[1]["body"]["messages"][0]["content"]
            )
            self.assertEqual(
                api.requests[2]["body"]["output_config"]["format"]["type"],
                "json_schema",
            )
            self.assertIn("about $", workspace.summary.read_text(encoding="utf-8"))

    def test_the_token_is_never_printed(self) -> None:
        for translation in (CHINESE, CHINESE.replace("[MIT](LICENSE)", "MIT")):
            with tempfile.TemporaryDirectory() as folder:
                workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
                code, stdout, stderr = self.translate(
                    workspace, FakeApi(translation=translation), actions=True
                )
                written = stdout + stderr + workspace.outputs()
                written += workspace.summary.read_text(encoding="utf-8")
                self.assertNotIn(TOKEN, written)

    def test_a_translation_up_to_date_needs_no_token_and_calls_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=ENGLISH)
            api = FakeApi()
            code, stdout, stderr = self.translate(
                workspace, api, environ={"ANTHROPIC_AUTH_TOKEN": ""}
            )
            self.assertEqual(code, 0, stderr)
            self.assertEqual(api.requests, [])
            self.assertIn("changed=false", workspace.outputs())
            self.assertFalse(workspace.out.exists())

    def test_a_translation_without_a_source_is_compared_in_full(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=None)
            api = FakeApi()
            code, stdout, stderr = self.translate(workspace, api)
            self.assertEqual(code, 0, stderr)
            self.assertIn(
                "Not known", api.requests[0]["body"]["messages"][0]["content"]
            )
            self.assertTrue(
                (workspace.out / ZH.path)
                .read_text(encoding="utf-8")
                .startswith("<!-- readme-translation-sync:")
            )

    def assertNothingOpened(self, workspace: Workspace, code: int) -> None:
        self.assertEqual(code, 1)
        self.assertFalse((workspace.out / ZH.path).exists())
        self.assertNotIn("changed=true", workspace.outputs())

    def test_a_translation_that_fails_the_checks_opens_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            api = FakeApi(translation=CHINESE.replace("[MIT](LICENSE)", "MIT"))
            code, stdout, stderr = self.translate(workspace, api)
            self.assertNothingOpened(workspace, code)
            self.assertIn("fails 1 check(s)", stderr)
            self.assertIn("LICENSE", stderr)
            self.assertEqual(len(api.requests), 1)  # no meaning check for it
            self.assertIn("LICENSE", workspace.summary.read_text(encoding="utf-8"))

    def test_a_difference_in_meaning_opens_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            difference = {
                "english": "Max researches prospects.",
                "back_translation": "Max writes the article.",
                "problem": "Max's task changed.",
            }
            code, stdout, stderr = self.translate(
                workspace, FakeApi(differences=[difference])
            )
            self.assertNothingOpened(workspace, code)
            self.assertIn("differs in meaning", stderr)
            self.assertIn("Max's task changed.", stderr)

    def test_claudes_stops_and_api_errors_open_nothing(self) -> None:
        cases = {
            "declined": sse("", "refusal", {"type": "refusal", "category": "cyber"}),
            "max_tokens": sse("<readme>\n半个", "max_tokens"),
            "isn't the agreed form": None,
            "may not be available to this organization": sync.HttpError(
                404,
                {"request-id": "req_test"},
                {
                    "type": "error",
                    "error": {
                        "type": "not_found_error",
                        "message": "model: claude-fable-5-2",
                    },
                },
            ),
            "HTTP 400 invalid_request_error": sync.HttpError(
                400,
                {},
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "spend limit reached",
                    },
                },
            ),
        }
        for expected, reply in cases.items():
            with self.subTest(expected), tempfile.TemporaryDirectory() as folder:
                workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
                api = FakeApi()
                if reply is None:
                    api.replies["compare"] = sse("not json")
                    expected = "didn't answer in the agreed form"
                else:
                    api.replies["translate"] = reply
                code, stdout, stderr = self.translate(workspace, api)
                self.assertNothingOpened(workspace, code)
                self.assertIn(expected, stderr)

    def test_an_overloaded_api_is_tried_again(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            api = FakeApi()
            api.failures["translate"] = [
                sync.HttpError(
                    529,
                    {},
                    {
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "Overloaded"},
                    },
                ),
                sync.StreamError({"type": "overloaded_error", "message": "Overloaded"}),
            ]
            code, stdout, stderr = self.translate(workspace, api)
            self.assertEqual(code, 0, stderr)
            self.assertTrue((workspace.out / ZH.path).exists())
            self.assertEqual(
                [api.kind(r["body"]) for r in api.requests].count("translate"), 3
            )

    def test_a_connection_dropped_mid_reply_is_tried_again(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            api = FakeApi()
            api.failures["translate"] = [
                http.client.IncompleteRead(b"<readme>\n"),
                ConnectionResetError("Connection reset by peer"),
            ]
            code, stdout, stderr = self.translate(workspace, api)
            self.assertEqual(code, 0, stderr)
            self.assertTrue((workspace.out / ZH.path).exists())
            self.assertEqual(
                [api.kind(r["body"]) for r in api.requests].count("translate"), 3
            )

    def test_a_third_failure_gives_up(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            api = FakeApi()
            overloaded = sync.HttpError(
                529,
                {},
                {
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                },
            )
            api.failures["translate"] = [overloaded, overloaded, overloaded]
            code, stdout, stderr = self.translate(workspace, api)
            self.assertNothingOpened(workspace, code)
            self.assertIn("HTTP 529", stderr)
            self.assertEqual(len(api.requests), 3)

    def test_a_reply_cut_before_message_stop_never_passes(self) -> None:
        # The meaning check's empty list of differences, without the stream's
        # last event: tried again, then the run fails.
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            api = FakeApi()
            api.replies["compare"] = sse(json.dumps({"differences": []}))[:-3]
            code, stdout, stderr = self.translate(workspace, api)
            self.assertNothingOpened(workspace, code)
            self.assertIn("the reply broke off", stderr)
            self.assertEqual(
                [api.kind(r["body"]) for r in api.requests].count("compare"), 3
            )

    def test_the_apis_retry_after_is_waited_out(self) -> None:
        # Trying again sooner than the API says would only fail again.
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            api = FakeApi()
            api.failures["translate"] = [
                sync.HttpError(429, {"retry-after": "150"}, RATE_LIMITED),
                sync.HttpError(429, {"retry-after": "soon"}, RATE_LIMITED),
            ]
            code, stdout, stderr = self.translate(workspace, api)
            self.assertEqual(code, 0, stderr)
            # The API's 150 seconds, then the run's own 30 for a Retry-After
            # it can't read.
            self.assertEqual(api.waits, [150.0, 30.0])

    def test_a_retry_after_longer_than_the_run_waits_stops_it(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            api = FakeApi()
            api.failures["translate"] = [
                sync.HttpError(429, {"retry-after": "900"}, RATE_LIMITED)
            ]
            code, stdout, stderr = self.translate(workspace, api)
            self.assertNothingOpened(workspace, code)
            self.assertIn("HTTP 429", stderr)
            self.assertIn("It asked for 900 seconds before another try", stderr)
            self.assertEqual(len(api.requests), 1)
            self.assertEqual(api.waits, [])

    def test_a_missing_token_stops_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
            api = FakeApi()
            code, stdout, stderr = self.translate(
                workspace, api, environ={"ANTHROPIC_AUTH_TOKEN": ""}
            )
            self.assertNothingOpened(workspace, code)
            self.assertIn("ANTHROPIC_AUTH_TOKEN", stderr)
            self.assertEqual(api.requests, [])


class Status(unittest.TestCase):
    def status(self, translation: str | None, source: str | None) -> str:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, translation, source)
            with running(workspace, FakeApi()):
                code, stdout, stderr = run(["status", "--root", str(workspace.root)])
            self.assertEqual(code, 0, stderr)
            return workspace.outputs()

    def test_behind_when_readme_changed_or_a_check_fails(self) -> None:
        self.assertIn("stale=false", self.status(CHINESE, source=ENGLISH))
        self.assertIn("stale=true", self.status(CHINESE, source=OLD_ENGLISH))
        self.assertIn("stale=true", self.status(CHINESE, source=None))
        self.assertIn("stale=true", self.status(None, source=None))
        # Up to date with README.md, but not with a changed glossary.
        self.assertIn(
            "stale=true",
            self.status(
                CHINESE.replace("## 看看团队如何工作", "## 团队在工作"), source=ENGLISH
            ),
        )


class Apply(unittest.TestCase):
    def apply(self, files: dict) -> tuple:
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        workspace = Workspace(folder, CHINESE, source=OLD_ENGLISH)
        incoming = pathlib.Path(folder, "incoming")
        incoming.mkdir()
        for name, text in files.items():
            (incoming / name).write_text(text, encoding="utf-8")
        with running(workspace, FakeApi()):
            code, stdout, stderr = run(
                ["apply", "--root", str(workspace.root), "--from", str(incoming)]
            )
        return code, stderr, workspace

    def test_a_checked_translation_is_put_in_place(self) -> None:
        text = sync.source_comment(sync.blob_id(ENGLISH)) + CHINESE
        code, stderr, workspace = self.apply({ZH.path: text})
        self.assertEqual(code, 0, stderr)
        self.assertEqual((workspace.root / ZH.path).read_text(encoding="utf-8"), text)
        outputs = workspace.outputs()
        self.assertIn("changed=true", outputs)
        self.assertIn("paths=README.zh.md", outputs)
        self.assertIn("files=README.zh.md", outputs)

    def test_only_checked_translations_of_this_readme_are_put_in_place(self) -> None:
        good = sync.source_comment(sync.blob_id(ENGLISH)) + CHINESE
        for files, expected in (
            ({ZH.path: good, "README.md": ENGLISH}, "Unexpected files"),
            (
                {ZH.path: sync.source_comment(sync.blob_id(OLD_ENGLISH)) + CHINESE},
                "wasn't translated from",
            ),
            ({ZH.path: good.replace("[MIT](LICENSE)", "MIT")}, "fails 1 check(s)"),
        ):
            with self.subTest(expected):
                code, stderr, workspace = self.apply(files)
                self.assertEqual(code, 1)
                self.assertIn(expected, stderr)
                current = (workspace.root / ZH.path).read_text(encoding="utf-8")
                self.assertEqual(
                    current, sync.source_comment(sync.blob_id(OLD_ENGLISH)) + CHINESE
                )
                self.assertEqual(
                    (workspace.root / "README.md").read_text(encoding="utf-8"), ENGLISH
                )


class Workflow(unittest.TestCase):
    """The federation rule trusts runs on dev, so the job that exchanges the
    OIDC token must only ever run there, and nothing else gets id-token."""

    def setUp(self) -> None:
        self.workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        self.jobs = self.workflow["jobs"]

    def test_it_runs_only_for_dev_and_by_hand(self) -> None:
        on = self.workflow.get("on", self.workflow.get(True))
        self.assertEqual(set(on), {"push", "workflow_dispatch"})
        self.assertEqual(on["push"]["branches"], ["dev"])
        self.assertIn("refs/heads/dev", self.jobs["translate"]["if"])
        self.assertNotIn("environment", self.jobs["translate"])

    def test_only_the_translate_job_can_mint_an_oidc_token(self) -> None:
        self.assertEqual(self.workflow["permissions"], {})
        with_id_token = [
            name
            for name, job in self.jobs.items()
            if (job.get("permissions") or {}).get("id-token")
        ]
        self.assertEqual(with_id_token, ["translate"])
        self.assertEqual(
            self.jobs["translate"]["permissions"],
            {"contents": "read", "id-token": "write"},
        )
        self.assertEqual(self.jobs["pull-request"]["permissions"], {"contents": "read"})
        self.assertEqual(
            self.jobs["close-outdated"]["permissions"], {"pull-requests": "read"}
        )

    def test_an_open_sync_pr_closes_once_readme_matches_dev_again(self) -> None:
        # After README.md is reverted, the translation on dev matches it again
        # (stale is false), so an open sync PR would land a translation of
        # what README.md no longer says.
        job = self.jobs["close-outdated"]
        self.assertIn("needs.translate.outputs.stale == 'false'", job["if"])
        close = next(
            step
            for step in job["steps"]
            if step.get("name") == "Close the sync PR that README.md no longer matches"
        )
        self.assertEqual(close["if"], "steps.outdated.outputs.number != ''")
        self.assertEqual(
            close["env"]["GH_TOKEN"], "${{ steps.app-token.outputs.token }}"
        )
        self.assertIn("gh pr close", close["run"])
        self.assertIn("--delete-branch", close["run"])
        find = next(step for step in job["steps"] if step.get("id") == "outdated")
        self.assertIn("automation/readme-translation-sync", find["run"])
        self.assertNotIn("if", find)

    def test_a_failed_run_closes_the_open_sync_pr(self) -> None:
        # The open sync PR may be for an earlier README.md or glossary. When a
        # job of a later run fails, or times out (it then ends cancelled), the
        # PR closes instead of merging a translation of what README.md may no
        # longer say. A run someone cancels does nothing.
        job = self.jobs["close-outdated"]
        self.assertEqual(job["needs"], ["translate", "pull-request"])
        # Any one of the three is enough: a stale run whose pull-request job
        # fails closes the PR. A stale run that succeeds leaves it open, and so
        # does a run someone cancels.
        self.assertEqual(
            " ".join(job["if"].split()),
            "!cancelled() && ( needs.translate.outputs.stale == 'false' || "
            "contains(needs.*.result, 'failure') || "
            "contains(needs.*.result, 'cancelled'))",
        )
        close = next(
            step
            for step in job["steps"]
            if step.get("name") == "Close the sync PR that README.md no longer matches"
        )
        self.assertEqual(
            close["env"]["RUN_FAILED"],
            "${{ contains(needs.*.result, 'failure')"
            " || contains(needs.*.result, 'cancelled') }}",
        )
        self.assertIn("actions/runs/$GITHUB_RUN_ID", close["run"])
        # Only a translate job that succeeded and changed a translation leads
        # to opening or updating it.
        self.assertEqual(
            self.jobs["pull-request"]["if"], "needs.translate.outputs.changed == 'true'"
        )

    def test_auto_merge_failing_leaves_the_new_sync_pr_open(self) -> None:
        # By then the PR is open and up to date. Failing the job over auto-merge
        # would make close-outdated close the PR the same run just opened.
        auto_merge = next(
            step
            for step in self.jobs["pull-request"]["steps"]
            if step.get("name") == "Turn on auto-merge"
        )
        self.assertIs(auto_merge.get("continue-on-error"), True)
        others = [
            step.get("name") or step.get("uses")
            for step in self.jobs["pull-request"]["steps"]
            if step.get("continue-on-error") and step is not auto_merge
        ]
        self.assertEqual(others, [])

    def test_actions_are_pinned_and_the_pr_holds_only_translations(self) -> None:
        for job in self.jobs.values():
            for step in job["steps"]:
                if "uses" in step:
                    self.assertRegex(step["uses"], r"@[0-9a-f]{40}$")
        pr = next(
            step
            for step in self.jobs["pull-request"]["steps"]
            if step.get("id") == "pr"
        )
        self.assertEqual(pr["with"]["add-paths"], "${{ steps.apply.outputs.paths }}")
        self.assertEqual(pr["with"]["base"], "dev")

    def test_the_exchange_masks_both_tokens_and_passes_one_on(self) -> None:
        steps = self.jobs["translate"]["steps"]
        exchange = next(step for step in steps if step.get("id") == "claude-token")
        script = exchange["with"]["script"]
        self.assertIn("core.getIDToken('https://api.anthropic.com')", script)
        self.assertIn("https://api.anthropic.com/v1/oauth/token", script)
        for field in (
            "grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer'",
            "assertion,",
            "federation_rule_id:",
            "organization_id:",
            "service_account_id:",
            "workspace_id:",
        ):
            self.assertIn(field, script)
        # Each token is masked before it is used, and neither is exported.
        self.assertLess(
            script.index("core.setSecret(assertion)"), script.index("fetch(")
        )
        self.assertLess(
            script.index("core.setSecret(token)"),
            script.index("core.setOutput('token', token)"),
        )
        self.assertNotIn("exportVariable", script)
        self.assertIn("redirect: 'error'", script)
        # Only the translate step gets the Claude API token.
        users = [
            step.get("name")
            for job in self.jobs.values()
            for step in job["steps"]
            if "steps.claude-token.outputs.token" in json.dumps(step)
        ]
        self.assertEqual(users, ["Translate and check"])
        translate = next(step for step in steps if step.get("id") == "translate")
        self.assertEqual(
            translate["env"],
            {"ANTHROPIC_AUTH_TOKEN": "${{ steps.claude-token.outputs.token }}"},
        )


if __name__ == "__main__":
    unittest.main()
