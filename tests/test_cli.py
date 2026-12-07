"""Single-instance lock: a second copy is refused, and the lock is free again once the holder is gone."""

from dataclasses import replace

import pytest

from arxiv_digest.cli import AlreadyRunning, _lock
from arxiv_digest.config import Settings


def test_lock_refuses_second_copy_and_is_released(tmp_path):
    s = replace(Settings(), data_dir=tmp_path)
    with _lock(s):
        with pytest.raises(AlreadyRunning):
            with _lock(s):
                pass
    with _lock(s):   # released on exit (the OS also releases it if the process is killed)
        pass
