"""Configurable presentation retention defaults and wire aliases."""

import pytest
from pydantic import ValidationError

from kohaku.config.schema import Config, SuperAgentRetentionConfig


def test_retention_config_defaults_and_serialization() -> None:
    config = Config()
    assert config.superagent.retention.delivered_presentations_days == 7
    assert config.superagent.retention.cleanup_interval_hours == 24
    assert config.model_dump(by_alias=True)["superagent"]["retention"] == {
        "deliveredPresentationsDays": 7,
        "cleanupIntervalHours": 24,
        "autoArchiveSessionsDays": 7,
    }
    assert "terminal_payload_days" not in SuperAgentRetentionConfig.model_fields


@pytest.mark.parametrize("camel", [False, True])
def test_retention_config_aliases(camel: bool) -> None:
    data = (
        {"deliveredPresentationsDays": 14, "cleanupIntervalHours": 2}
        if camel else {"delivered_presentations_days": 14, "cleanup_interval_hours": 2}
    )
    config = Config.model_validate({"superagent": {"retention": data}})
    assert config.superagent.retention.delivered_presentations_days == 14
    assert config.superagent.retention.cleanup_interval_hours == 2


@pytest.mark.parametrize("field", ["deliveredPresentationsDays", "cleanupIntervalHours"])
@pytest.mark.parametrize("value", [0, -1, True, "7", 1.5])
def test_retention_config_requires_positive_integers(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        SuperAgentRetentionConfig.model_validate({field: value})


@pytest.mark.parametrize("camel,snake", [
    ("deliveredPresentationsDays", "delivered_presentations_days"),
    ("cleanupIntervalHours", "cleanup_interval_hours"),
    ("autoArchiveSessionsDays", "auto_archive_sessions_days"),
])
def test_retention_config_rejects_conflicting_aliases(camel: str, snake: str) -> None:
    with pytest.raises(ValidationError, match="Specify only one"):
        SuperAgentRetentionConfig.model_validate({camel: 7, snake: 7})


def test_auto_archive_can_be_turned_off_but_not_negative() -> None:
    for field in ("autoArchiveSessionsDays", "auto_archive_sessions_days"):
        assert SuperAgentRetentionConfig.model_validate({field: 0}).auto_archive_sessions_days == 0
        for value in (-1, True, "7", 1.5):
            with pytest.raises(ValidationError):
                SuperAgentRetentionConfig.model_validate({field: value})
