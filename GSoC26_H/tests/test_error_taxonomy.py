import unittest

from src.evaluation.error_taxonomy import ErrorType, ExtractionResult


def classify(predicate):
    result = ExtractionResult(
        "1", "test sentence", "A", "dbo:test", "B", "A", predicate, "B"
    )
    result.classify_error()
    return result.error_type


class TestCopulaCheck(unittest.TestCase):
    def test_copula_is_a_placeholder(self):
        for predicate in ["है", "था", "था।", "(है)", "है|", "“था”"]:
            with self.subTest(predicate=predicate):
                self.assertEqual(
                    classify(predicate), ErrorType.PREDICATE_PLACEHOLDER
                )

    def test_copula_letters_inside_a_word_are_not_a_placeholder(self):
        for predicate in ["की स्थापना", "जन्म स्थान", "उन्होंने"]:
            with self.subTest(predicate=predicate):
                self.assertNotEqual(
                    classify(predicate), ErrorType.PREDICATE_PLACEHOLDER
                )


if __name__ == "__main__":
    unittest.main()
