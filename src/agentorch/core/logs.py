"""Logging setup. Named logs.py, not logging.py, so it never hides Python's own logging module."""

import logging

import structlog


def configure_logging(level: str = "INFO", json: bool = False) -> None:
    # dev: colored human-readable lines. prod: one JSON object per line (for log tools).
    renderer = structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer()
    structlog.configure(
        processors=[  # each log event passes through these, in order
            structlog.processors.add_log_level,  # adds level=info
            structlog.processors.TimeStamper(fmt="iso"),  # adds timestamp
            renderer,  # turns the event dict into text
        ],
        # drop events below this level; .upper() because .env may say "info"
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level.upper()]
        ),
    )


def get_logger(**binds: object):
    # binds: key=values attached to every line this logger writes
    return structlog.get_logger().bind(**binds)
