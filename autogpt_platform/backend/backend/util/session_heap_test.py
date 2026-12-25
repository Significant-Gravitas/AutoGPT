"""What a full garbage collection walks while tests run."""

import gc


def test_a_full_collection_leaves_out_what_importing_the_tests_made():
    """Most of the heap here is imported modules, however few tests run."""
    assert gc.get_freeze_count() > len(gc.get_objects(generation=2))
