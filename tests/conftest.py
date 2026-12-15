import pytest

from retention.config import ARTIFACTS


@pytest.fixture(scope="session")
def service():
    """The real service on the real artifacts (built once if missing)."""
    if not (ARTIFACTS / "book.csv").exists():
        from retention import pipeline

        pipeline.main()
    from retention.service import RetentionService

    return RetentionService.from_artifacts()
