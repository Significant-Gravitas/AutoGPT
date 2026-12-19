import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks.google.business_profile_insights import (
    GoogleBusinessProfileGetPerformanceBlock,
)
from backend.blocks.google.business_profile_locations import (
    GoogleBusinessProfileListLocationsBlock,
)
from backend.blocks.google.business_profile_photos import (
    GoogleBusinessProfileAddPhotoBlock,
)
from backend.blocks.google.business_profile_posts import (
    GoogleBusinessProfileCreatePostBlock,
)
from backend.blocks.google.business_profile_reviews import (
    GoogleBusinessProfileListReviewsBlock,
    GoogleBusinessProfileReplyToReviewBlock,
)
from backend.blocks.google.business_profile_search_keywords import (
    GoogleBusinessProfileGetSearchKeywordsBlock,
)
from backend.blocks.google.business_profile_updates import (
    GoogleBusinessProfileUpdateHoursBlock,
    GoogleBusinessProfileUpdateInfoBlock,
)


@pytest.mark.parametrize(
    ("block", "effect", "irreversible"),
    [
        (GoogleBusinessProfileListLocationsBlock, BlockEffect.READ, False),
        (GoogleBusinessProfileListReviewsBlock, BlockEffect.READ, False),
        (GoogleBusinessProfileGetPerformanceBlock, BlockEffect.READ, False),
        (GoogleBusinessProfileGetSearchKeywordsBlock, BlockEffect.READ, False),
        (GoogleBusinessProfileUpdateHoursBlock, BlockEffect.EXTERNAL, False),
        (GoogleBusinessProfileUpdateInfoBlock, BlockEffect.EXTERNAL, False),
        # Each reaches people as soon as it is made: the reviewer is told of a
        # reply, and a post or photo is public.
        (GoogleBusinessProfileAddPhotoBlock, BlockEffect.EXTERNAL, True),
        (GoogleBusinessProfileReplyToReviewBlock, BlockEffect.EXTERNAL, True),
        (GoogleBusinessProfileCreatePostBlock, BlockEffect.EXTERNAL, True),
    ],
)
def test_block_declares_what_it_does(
    block: type[Block], effect: BlockEffect, irreversible: bool
):
    # Otto runs reads without asking and asks before changing a public listing.
    instance = block()
    assert (instance.effect, instance.is_irreversible_action) == (effect, irreversible)
