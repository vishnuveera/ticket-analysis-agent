"""Input validation helpers for ticket spreadsheet analysis."""

from typing import Iterable, Optional


def validate_analysis_inputs(
    available_sheets: Iterable[str],
    sheet_name: str,
    available_columns: Iterable[str],
    id_column: str,
    summary_column: str,
    resolution_column: Optional[str] = None,
    duration_months: int = 1,
) -> None:
    """Validate user-selected sheet/columns and analysis duration."""
    sheets = list(available_sheets)
    columns = list(available_columns)

    if not sheet_name or sheet_name not in sheets:
        raise ValueError("Selected worksheet does not exist in the uploaded workbook.")

    if not id_column or id_column not in columns:
        raise ValueError("Selected ticket ID column does not exist in the worksheet.")

    if not summary_column or summary_column not in columns:
        raise ValueError("Selected summary column does not exist in the worksheet.")

    if resolution_column and resolution_column not in columns:
        raise ValueError("Selected resolution column does not exist in the worksheet.")

    if isinstance(duration_months, bool) or not isinstance(duration_months, int):
        raise ValueError("Analysis duration must be an integer number of months.")

    if not 1 <= duration_months <= 120:
        raise ValueError("Analysis duration must be between 1 and 120 months.")
