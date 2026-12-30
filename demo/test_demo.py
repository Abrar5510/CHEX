"""Run with: python -m unittest discover -s demo"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import documents
import model
import prompts
import views

NDA = (HERE / "sample_contracts/nda.txt").read_text(encoding="utf-8")


def reply(*texts):
    return mock.patch.object(model, "_send", side_effect=texts)


class Quotes(unittest.TestCase):
    def test_finds_a_quote_whose_spacing_and_capitals_differ(self):
        (start, end), = model.find_quote(NDA, "shall commence on the\n effective date")
        self.assertEqual(NDA[start:end], "shall commence on the Effective Date")

    def test_finds_both_sides_of_an_ellipsis(self):
        self.assertEqual(len(model.find_quote(NDA, "This Agreement shall commence ... a period of three (3) years")), 2)

    def test_refuses_a_quote_that_is_only_partly_there(self):
        self.assertEqual(model.find_quote(NDA, "shall commence ... for ninety days"), [])
        self.assertEqual(model.find_quote(NDA, ""), [])

    def test_warns_when_the_quote_was_made_up(self):
        made_up = model.Answer(label="GROUNDED", answer="90 days", citation="a term of ninety days")
        page = views.answer(made_up, NDA)
        self.assertIn("Not confirmed", page)
        self.assertIn("not in your document", page)
        self.assertNotIn("<mark>", page)

    def test_escapes_the_document_and_the_model(self):
        page = views.answer(model.Answer(label="GROUNDED", answer="<b>", citation="<script>x"), "a <script>x</script>")
        self.assertIn("<mark>&lt;script&gt;x</mark>", page)
        self.assertNotIn("<script>", page)
        self.assertNotIn("<b>", page)


class Replies(unittest.TestCase):
    def test_reads_json_with_text_and_braces_around_it(self):
        with reply('I think {so}: {"label": "ABSENT", "reasoning": "No {such} clause."} Done.'):
            self.assertEqual(model.ask_contract(NDA, "?").reasoning, "No {such} clause.")

    def test_asks_again_and_never_calls_an_unreadable_reply_absent(self):
        with reply("no", "still no") as sent, self.assertRaises(model.ModelError):
            model.ask_contract(NDA, "?")
        self.assertEqual(sent.call_count, 2)

    def test_does_not_take_an_unrelated_object_for_an_empty_summary(self):
        with reply('{"error": "busy"}', '{"total_credits": "£5"}'):
            self.assertEqual(model.summarise("x").total_credits, "£5")

    def test_prompt_is_the_one_the_model_was_trained_with(self):
        from training.prompt_template import SYSTEM_PROMPT
        self.assertEqual(prompts.SYSTEM_PROMPT, SYSTEM_PROMPT)


class Documents(unittest.TestCase):
    def read(self, name, content):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / name
            path.write_bytes(content)
            return documents.read("", [str(path)])

    def test_keeps_the_sample_statement_whole(self):
        sample = (HERE / "sample_statements/sample_statement.txt").read_text(encoding="utf-8")
        self.assertEqual(len(documents.split(sample)), 1)
        self.assertEqual(documents.split("one\n---\ntwo"), ["one", "two"])

    def test_reads_a_csv_with_lines_above_the_table(self):
        texts, _ = self.read("a.csv", 'My bank\n\nDate,About,Amount\n1 May,"Rent, May",-900\n'.encode())
        self.assertEqual(texts, ["My bank\nDate, About, Amount\n1 May, Rent, May, -900"])

    def test_reads_ofx_without_closing_tags(self):
        texts, _ = self.read("a.ofx", b"<STMTTRN>\n<DTPOSTED>20250315120000[0:GMT]\n<TRNAMT>-9.99\n<NAME>Spotify\n<STMTTRN>\n<TRNAMT>5\n")
        self.assertEqual(texts, ["Date, Description, Amount\n2025-03-15, Spotify, -9.99\n5"])

    def test_names_the_file_that_could_not_be_opened(self):
        texts, problems = self.read("broken.pdf", b"not a pdf")
        self.assertEqual((texts, problems), ([], ["broken.pdf could not be opened."]))


if __name__ == "__main__":
    unittest.main()
