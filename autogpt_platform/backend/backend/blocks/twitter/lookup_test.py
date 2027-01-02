import pytest
import tweepy
from tweepy.client import Response

from backend.blocks.twitter._auth import TEST_CREDENTIALS
from backend.blocks.twitter.tweets.tweet_lookup import TwitterGetTweetBlock
from backend.blocks.twitter.users.user_lookup import TwitterGetUserBlock


@pytest.mark.parametrize(
    "block_class, message",
    [
        (TwitterGetTweetBlock, "Unexpected error: Tweet not found"),
        (TwitterGetUserBlock, "Tweepy Error: User not found"),
    ],
)
async def test_a_lookup_that_finds_nothing_says_so(monkeypatch, block_class, message):
    monkeypatch.setattr(tweepy, "Client", _EmptyClient)
    block = block_class()
    inputs = block.input_schema(**block.test_input)

    outputs = [o async for o in block.run(inputs, credentials=TEST_CREDENTIALS)]

    assert outputs == [("error", message)]


class _EmptyClient:
    def __init__(self, **kwargs):
        pass

    def get_tweet(self, **params):
        return Response(data=None, includes={}, errors=[], meta={})

    get_user = get_tweet
