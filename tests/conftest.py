import pytest

from phishscope.data import synthetic


@pytest.fixture(scope="session")
def syn():
    return synthetic(n=800, seed=1)
