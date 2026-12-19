"""Counting the calls a server still has as it is told to stop, while its
event loop's thread ends one of them (`report_calls_in_flight_at_shutdown`)."""

from collections import Counter
from collections.abc import Iterator

from prometheus_client import REGISTRY

from backend.util.rpc_metrics import report_calls_in_flight_at_shutdown


class _OneEndsMidRead(Counter):
    """Calls in flight, one of which ends while they are read item by item:
    the bad order between the signal's thread, counting, and the event
    loop's thread, ending a call, forced at the read."""

    def items(self) -> Iterator[tuple[str, int]]:
        ended = False
        for pair in super().items():
            yield pair
            if not ended:
                ended = True
                del self["quick"]


def test_calls_ending_as_the_stop_counts_them_are_counted_without_error():
    """The count reads the calls in flight once, in a single copy, so a call
    that ends meanwhile neither breaks the count nor stops the shutdown: both
    calls the stop found are counted."""
    labels = {"service": "_StoppedMidCall"}
    name = "autogpt_rpc_calls_in_flight_at_shutdown_total"
    before = REGISTRY.get_sample_value(name, labels) or 0.0

    report_calls_in_flight_at_shutdown(
        "_StoppedMidCall", _OneEndsMidRead({"long": 1, "quick": 1})
    )

    assert (REGISTRY.get_sample_value(name, labels) or 0.0) - before == 2
