import pytest
from pydantic import ValidationError

from anomalydetection.settings import Settings


def test_reads_se_api_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SE_API_URL", "https://example.org/v1/se_telemetry/abc")
    assert str(Settings(_env_file=None).se_api_url) == "https://example.org/v1/se_telemetry/abc"


@pytest.mark.parametrize("value", [None, "not a url"])
def test_missing_or_invalid_url_rejected(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("SE_API_URL", raising=False)
    else:
        monkeypatch.setenv("SE_API_URL", value)
    with pytest.raises(ValidationError, match="se_api_url"):
        Settings(_env_file=None)
