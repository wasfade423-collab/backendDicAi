import pytest

from app import db
from app.config import settings
from app.security import reset_limiteur


@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "request_delay", 0)
    monkeypatch.setattr(settings, "llm_delay_seconds", 0)
    monkeypatch.setattr(settings, "vectorstore_enabled", False)
    reset_limiteur()
    db.init_db(f"sqlite:///{tmp_path / 'test.db'}")
    yield
    reset_limiteur()
