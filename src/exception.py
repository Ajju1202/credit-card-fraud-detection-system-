"""Custom exception helpers with traceback-safe formatting."""

from __future__ import annotations

import types
from typing import Any


def error_message_details(error: object, error_detail: types.ModuleType | Any) -> str:
    """Format an error message with script name and line number when a traceback exists."""
    _, _, exc_tb = error_detail.exc_info()
    if exc_tb is None:
        return f"Error occurred: [{error}]"

    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno
    return (
        f"Error occurred in script: [{file_name}] "
        f"at line number: [{line_number}] error message: [{error}]"
    )


class CustomException(Exception):
    """Exception enriched with script and line details when raised inside an except block."""

    def __init__(self, error_message: object, error_detail: types.ModuleType | Any) -> None:
        super().__init__(str(error_message))
        self.error_message = error_message_details(error_message, error_detail=error_detail)

    def __str__(self) -> str:
        return self.error_message