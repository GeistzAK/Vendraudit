import pytest

from small_data import write_small_data


@pytest.fixture
def root(tmp_path):
    return write_small_data(tmp_path)
