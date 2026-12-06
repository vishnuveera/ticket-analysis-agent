import pytest

from input_validation import validate_analysis_inputs


SHEETS = ["Tickets", "Lookup"]
COLUMNS = ["Ticket ID", "Summary", "Resolution"]


def test_accepts_valid_analysis_selection():
    validate_analysis_inputs(SHEETS, "Tickets", COLUMNS, "Ticket ID", "Summary", "Resolution", 6)


@pytest.mark.parametrize("sheet", ["", "tickets", "Missing"])
def test_rejects_unknown_sheet(sheet):
    with pytest.raises(ValueError, match="worksheet"):
        validate_analysis_inputs(SHEETS, sheet, COLUMNS, "Ticket ID", "Summary")


@pytest.mark.parametrize("column", ["", "ticket id", "Missing"])
def test_rejects_unknown_ticket_id_column(column):
    with pytest.raises(ValueError, match="ID column"):
        validate_analysis_inputs(SHEETS, "Tickets", COLUMNS, column, "Summary")


def test_rejects_unknown_summary_column():
    with pytest.raises(ValueError, match="summary column"):
        validate_analysis_inputs(SHEETS, "Tickets", COLUMNS, "Ticket ID", "Description")


def test_rejects_unknown_optional_resolution_column():
    with pytest.raises(ValueError, match="resolution column"):
        validate_analysis_inputs(SHEETS, "Tickets", COLUMNS, "Ticket ID", "Summary", "Notes")


@pytest.mark.parametrize("duration", [0, -1, 121, True, 1.5, "3"])
def test_rejects_invalid_duration(duration):
    with pytest.raises(ValueError, match="duration"):
        validate_analysis_inputs(SHEETS, "Tickets", COLUMNS, "Ticket ID", "Summary", duration_months=duration)


def test_allows_missing_optional_resolution_column():
    validate_analysis_inputs(SHEETS, "Tickets", COLUMNS, "Ticket ID", "Summary", None, 1)
