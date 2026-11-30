import numpy as np
import pytest

from stratflow.stores.numpy_store import NumpyVectorStore
from stratflow.stores.qdrant_store import QdrantVectorStore


@pytest.mark.parametrize("store", [NumpyVectorStore, QdrantVectorStore])
def test_store_contract_and_filters(store):
    backend = store()
    vectors = np.array([[0., 0.], [1., 1.], [5., 5.]])
    backend.upsert(vectors, [{"regime": "low"}, {"regime": "high"},
                             {"regime": "low"}])
    found = backend.query(np.array([1.1, 1.1]), k=2)
    assert found[0].id == 1
    assert found[0].distance < found[1].distance
    filtered = backend.query(np.array([1.1, 1.1]), k=2, filters={"regime": "low"})
    assert {neighbor.id for neighbor in filtered} == {0, 2}


def test_numpy_wrong_dimension():
    store = NumpyVectorStore()
    store.upsert(np.array([[1., 2.]]), [{}])
    with pytest.raises(ValueError, match="dimension"):
        store.query(np.array([1., 2., 3.]), k=1)

