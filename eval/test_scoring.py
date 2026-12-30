"""An unreadable reply must never pass for ABSENT. Run with: python -m unittest eval/test_scoring.py"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.modules.setdefault("torch", mock.MagicMock())  # Only needed to load a real model.

from data.schema import Label
from eval.metrics import compute_overall_accuracy, compute_per_class_metrics
from serving.bank_statement import BankStatementAnalyzer
from serving.inference import ContractAnalyzer


def contract_analyzer(reply: str) -> ContractAnalyzer:
    analyzer = ContractAnalyzer.__new__(ContractAnalyzer)
    analyzer._pipe = lambda prompt: [{"generated_text": reply}]
    analyzer._tokenizer = mock.MagicMock()
    analyzer._tokenizer.encode.return_value = []
    return analyzer


class UnreadableReplies(unittest.TestCase):
    def test_contract_answer_raises(self):
        for reply in ("no json here", '{"label": "MAYBE"}'):
            with self.assertRaises(ValueError):
                contract_analyzer(reply).analyze("text", "?")

    def test_statement_answer_raises(self):
        for reply in ("no json here", '{"label": "MAYBE"}', '{"answer": "£5"}'):
            with self.assertRaises(ValueError):
                BankStatementAnalyzer(contract_analyzer(reply)).answer_question("text", "?")

    def test_readable_answer_is_kept(self):
        reply = '{"question": "?", "label": "ABSENT", "reasoning": "Not there."}'
        self.assertIs(contract_analyzer(reply).analyze("text", "?").label, Label.ABSENT)

    def test_is_scored_as_wrong(self):
        predictions, truths = [None, Label.ABSENT], [Label.ABSENT, Label.ABSENT]
        self.assertEqual(compute_overall_accuracy(predictions, truths), 0.5)
        self.assertEqual(compute_per_class_metrics(predictions, truths)["ABSENT"]["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
