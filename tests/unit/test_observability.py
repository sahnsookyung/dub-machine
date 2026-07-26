from __future__ import annotations

import json
import logging

from dubcore.observability import log_event


def test_structured_event_records_operational_fields_without_dialogue_content(caplog) -> None:
    logger = logging.getLogger("dub-machine-test")
    with caplog.at_level(logging.INFO, logger=logger.name):
        log_event(
            logger,
            logging.INFO,
            "stage_completed",
            job_id="job_1",
            duration_ms=42,
        )

    event = json.loads(caplog.records[0].message)
    assert event["event"] == "stage_completed"
    assert event["job_id"] == "job_1"
    assert event["duration_ms"] == 42
    assert "timestamp" in event
