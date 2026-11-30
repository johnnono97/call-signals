from app.models import CallAnalysis, SIGNAL_NAMES


class LineRangeError(ValueError):
    """Raised when evidence line numbers are outside the valid range."""
    pass


def check_line_numbers_in_range(analysis: CallAnalysis, num_turns: int) -> None:
    """
    Validate that all evidence line numbers in the analysis are within range(num_turns).

    Args:
        analysis: The CallAnalysis model to validate.
        num_turns: The number of turns in the transcript (valid range is 0 to num_turns-1).

    Raises:
        LineRangeError: If any evidence line number is outside the valid range.
    """
    invalid_indices = []

    for signal_name in SIGNAL_NAMES:
        signal_result = getattr(analysis, signal_name)
        for line_num in signal_result.evidence_lines:
            if line_num not in range(num_turns):
                invalid_indices.append((signal_name, line_num))

    if invalid_indices:
        raise LineRangeError(
            f"Evidence line numbers outside valid range [0, {num_turns}): {invalid_indices}"
        )
