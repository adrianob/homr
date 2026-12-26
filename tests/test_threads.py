import os
import unittest
from unittest import mock

from homr.threads import session_options


class TestThreads(unittest.TestCase):
    def test_no_limit_by_default(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop("HOMR_THREADS", None)
            self.assertEqual(session_options().intra_op_num_threads, 0)

    def test_limit(self) -> None:
        with mock.patch.dict(os.environ, {"HOMR_THREADS": "2"}):
            options = session_options()
        self.assertEqual(options.intra_op_num_threads, 2)
        self.assertEqual(options.get_session_config_entry("session.intra_op.allow_spinning"), "0")

    def test_nonsense_is_ignored(self) -> None:
        for value in ("", "0", "-1", "many"):
            with mock.patch.dict(os.environ, {"HOMR_THREADS": value}):
                self.assertEqual(session_options().intra_op_num_threads, 0)
