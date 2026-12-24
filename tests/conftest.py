import pytest


@pytest.fixture(autouse=True)
def isolated_metrics_log(tmp_path, monkeypatch):
    """Keep tests from appending to the real data/metrics.jsonl."""
    log = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("METRICS_LOG", str(log))
    return log
