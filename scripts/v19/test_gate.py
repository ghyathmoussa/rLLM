"""CPU tests for strict result accounting; no model or GPU needed."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gate


class ExactResultTests(unittest.TestCase):
    def evaluate(self, text, status=0):
        with tempfile.TemporaryDirectory() as directory:
            def fake_command(_args, log):
                log.write(text)
                return status
            with patch.object(gate, "LOGS", Path(directory)), patch.object(gate, "command", fake_command):
                gate.exact("unused", "test::example", io.StringIO())

    def test_one_pass(self):
        self.evaluate("test result: ok. 1 passed; 0 failed; 0 ignored; 0 filtered out\n")

    def test_name_containing_skipped_passes(self):
        self.evaluate("test lora::target_is_skipped_not_fatal ... ok\n"
                      "test result: ok. 1 passed; 0 failed; 0 ignored;")

    def test_zero_ignored_failed_and_silent_skip_rejected(self):
        for text, code in [
            ("test result: ok. 0 passed; 0 failed; 0 ignored;", 0),
            ("test result: ok. 0 passed; 0 failed; 1 ignored;", 0),
            ("test result: ok. 1 passed; 0 failed; 0 ignored;", 1),
            ("skipping cuda test\ntest result: ok. 1 passed; 0 failed; 0 ignored;", 0),
        ]:
            with self.subTest(text=text, code=code), self.assertRaises(AssertionError):
                self.evaluate(text, code)


if __name__ == "__main__":
    unittest.main()
