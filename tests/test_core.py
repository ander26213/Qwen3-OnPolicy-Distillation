import copy
import unittest

from src.core import (build_feature, check_splits, pad_features, parse_answer,
                      score_prediction, summarize, target_text)
from src.prepare import split_rows
from src.report import check_comparable


class CharacterTokenizer:
    eos_token = "~"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return messages[0]["content"] + "\n<assistant>\n<think>\n\n</think>\n\n"

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(char) for char in text]}


def example(identifier="a", question="What is 2 + 3?"):
    return {"id": identifier, "question": question, "answer": "2 + 3 = <<2+3=5>>5.\n#### 5"}


class CoreTests(unittest.TestCase):
    def test_numeric_normalization(self):
        for text, expected in [("work\n#### +1,200.00", "1200"), ("#### -0.00", "0"),
                               ("#### -.50", "-0.5"), ("#### 0.125", "0.125")]:
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text), expected)

    def test_parser_never_guesses_from_prose(self):
        for text in ("The answer is 5", "#### 5\nActually 6", "#### 5 dollars",
                     "#### 12,34", "#### nan", "", "#### 1/2"):
            self.assertIsNone(parse_answer(text), text)
        self.assertEqual(parse_answer("#### 1\ncorrection\n#### 5\n\n"), "5")

    def test_supervision_modes_keep_same_final_answer(self):
        row = example()
        self.assertEqual(target_text(row, "answer_only"), "#### 5")
        self.assertNotIn("<<", target_text(row, "reasoning"))
        self.assertEqual(parse_answer(target_text(row, "reasoning")), "5")
        with self.assertRaises(ValueError):
            target_text(row, "unknown")

    def test_prompt_mask_includes_empty_thinking_prefix(self):
        feature = build_feature(CharacterTokenizer(), example(), "answer_only", 1024)
        supervised = [label for label in feature["labels"] if label != -100]
        self.assertEqual("".join(map(chr, supervised)), "#### 5~")
        self.assertEqual(len(feature["input_ids"]), len(feature["labels"]))

    def test_padding_does_not_mask_real_eos_when_pad_equals_eos(self):
        short = build_feature(CharacterTokenizer(), example(), "answer_only", 1024)
        long = build_feature(CharacterTokenizer(), example(), "reasoning", 1024)
        batch = pad_features([short, long], ord("~"))
        end = len(short["input_ids"])
        self.assertEqual(batch["labels"][0][end - 1], ord("~"))
        self.assertTrue(all(value == -100 for value in batch["labels"][0][end:]))
        self.assertTrue(all(value == 0 for value in batch["attention_mask"][0][end:]))

    def test_overlength_answer_is_rejected_not_truncated(self):
        with self.assertRaisesRegex(ValueError, "silently truncate"):
            build_feature(CharacterTokenizer(), example(), "reasoning", 16)

    def test_leakage_with_different_ids_is_rejected(self):
        with self.assertRaises(ValueError):
            check_splits({"train": [example()], "val": [example("b", " WHAT is 2 + 3? ")]})

    def test_split_is_reproducible_and_disjoint(self):
        train = [example(str(i), f"question {i}") for i in range(12)]
        test = [example(f"t{i}", f"held out {i}") for i in range(4)]
        a = split_rows(train, test, 8, 2, 4, 42)
        self.assertEqual(a, split_rows(train, test, 8, 2, 4, 42))
        self.assertNotEqual(a, split_rows(train, test, 8, 2, 4, 43))
        check_splits(a)
        self.assertTrue(all(row["id"].startswith("t") for row in a["test"]))

    def test_short_dataset_fails_instead_of_shrinking_splits(self):
        with self.assertRaises(ValueError):
            split_rows([example()], [example("b", "other question")], 1, 1, 1, 42)

    def test_parse_failures_count_as_wrong(self):
        rows = [score_prediction(example(), "#### 5.0", 4, 0.1),
                score_prediction(example("b"), "Answer: 5", 3, 0.2, True)]
        result = summarize(rows)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["parse_failure_rate"], 0.5)
        self.assertEqual(result["truncation_rate"], 0.5)

    def test_report_rejects_different_generation_budgets(self):
        rows = [score_prediction(example(), "#### 5", 4, 0.1)]
        meta = {key: "same" for key in ("model_name", "resolved_revision", "data_manifest",
                "split", "prompt_version", "device", "dtype", "environment")}
        meta.update(label="baseline", training=None, decoding={"max_new_tokens": 256},
                    metrics=summarize(rows))
        changed = copy.deepcopy(meta)
        changed["decoding"]["max_new_tokens"] = 512
        with self.assertRaisesRegex(ValueError, "decoding"):
            check_comparable([meta, changed], [rows, rows])


if __name__ == "__main__":
    unittest.main()
