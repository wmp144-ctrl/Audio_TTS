import unittest

from app.core.textnorm import normalize_persian_chars, to_persian_digits


class TextNormTests(unittest.TestCase):
    def test_folds_arabic_letters_to_persian(self):
        self.assertEqual(normalize_persian_chars("كتاب علي"), "کتاب علی")

    def test_collapses_spaces_but_keeps_newlines(self):
        self.assertEqual(normalize_persian_chars("سلام   دنیا\n  خوبی"), "سلام دنیا\nخوبی")

    def test_does_not_remove_zwnj(self):
        self.assertEqual(normalize_persian_chars("می‌شود"), "می‌شود")

    def test_empty(self):
        self.assertEqual(normalize_persian_chars(""), "")

    def test_digits(self):
        self.assertEqual(to_persian_digits("123"), "۱۲۳")


if __name__ == "__main__":
    unittest.main()
