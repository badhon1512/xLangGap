from langgap.core.catalog import DOMAINS, INTENT_NAMES


def test_massive_catalog_shape():
    assert len(INTENT_NAMES) == 60
    assert len(set(INTENT_NAMES)) == 60
    assert len(DOMAINS) == 18
