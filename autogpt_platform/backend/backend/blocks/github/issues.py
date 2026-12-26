import re
from typing import Literal
from urllib.parse import quote, unquote, urlparse

from typing_extensions import TypedDict

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField

from ._api import (
    GITHUB_API_URL,
    convert_comment_url_to_api_endpoint,
    get_api,
    get_paginated,
)
from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    GithubCredentials,
    GithubCredentialsField,
    GithubCredentialsInput,
)


def _issue_labels_url(issue_url: str) -> str:
    """Labels endpoint of an issue or pull request URL.

    GitHub serves labels only under `issues/{number}`, also for pull requests.
    A query, fragment or anything after the number is dropped.
    Raises ValueError for any other URL, one on another host included: the
    request always goes to GitHub, so it would change a repository the URL
    doesn't name.
    """
    text = issue_url.strip()
    url = urlparse(text if "://" in text else f"https://{text.lstrip('/')}")
    prefix = _ISSUE_PATH_PREFIXES.get(url.hostname or "")
    dots = {".", ".."} & {unquote(part) for part in url.path.split("/")}
    # Requests reads a backslash as a slash, so it could hide a dot segment.
    if prefix is None or dots or "\\" in text:
        found = None
    else:
        found = re.match(
            rf"({prefix}/[^/]+/[^/]+)/(?:pulls?|issues)/([0-9]+)(?:/|$)", url.path
        )
    if not found:
        # Without any user name, password or query, which could hold a secret.
        raise ValueError(
            f"Not a GitHub issue or pull request URL: {url.hostname or ''}{url.path}"
        )
    host = (url.hostname or "").removeprefix("www.")
    return f"https://{host}{found[1]}/issues/{found[2]}/labels"


# Where an issue's path starts on each host.
_ISSUE_PATH_PREFIXES = {
    "github.com": "",
    "www.github.com": "",
    "api.github.com": "/repos",
}


class GithubCommentBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        issue_url: str = SchemaField(
            description="URL of the GitHub issue or pull request",
            placeholder="https://github.com/owner/repo/issues/1",
        )
        comment: str = SchemaField(
            description="Comment to post on the issue or pull request",
            placeholder="Enter your comment",
        )

    class Output(BlockSchemaOutput):
        id: int = SchemaField(description="ID of the created comment")
        url: str = SchemaField(description="URL to the comment on GitHub")
        error: str = SchemaField(
            description="Error message if the comment posting failed"
        )

    def __init__(self):
        super().__init__(
            id="a8db4d8d-db1c-4a25-a1b0-416a8c33602b",
            description="A block that posts comments on GitHub issues or pull requests using the GitHub API.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubCommentBlock.Input,
            output_schema=GithubCommentBlock.Output,
            test_input=[
                {
                    "issue_url": "https://github.com/owner/repo/issues/1",
                    "comment": "This is a test comment.",
                    "credentials": TEST_CREDENTIALS_INPUT,
                },
                {
                    "issue_url": "https://github.com/owner/repo/pull/1",
                    "comment": "This is a test comment.",
                    "credentials": TEST_CREDENTIALS_INPUT,
                },
            ],
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("id", 1337),
                ("url", "https://github.com/owner/repo/issues/1#issuecomment-1337"),
                ("id", 1337),
                (
                    "url",
                    "https://github.com/owner/repo/issues/1#issuecomment-1337",
                ),
            ],
            test_mock={
                "post_comment": lambda *args, **kwargs: (
                    1337,
                    "https://github.com/owner/repo/issues/1#issuecomment-1337",
                )
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    def _parse_issue_or_pr_url(issue_url: str) -> tuple[str, str, str, str, str, str]:
        raw = issue_url.strip()
        if "://" not in raw:
            raw = f"https://{raw}"
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if (
            host == "api.github.com"
            and len(parts) >= 5
            and parts[0] == "repos"
            and parts[3] in ("issues", "pull", "pulls")
        ):
            kind = "pull" if parts[3] in ("pull", "pulls") else "issues"
            return (
                parsed.scheme or "https",
                parsed.netloc or "api.github.com",
                parts[1],
                parts[2],
                kind,
                parts[4],
            )
        if (
            host in ("github.com", "www.github.com")
            and len(parts) >= 4
            and parts[2] in ("issues", "pull")
        ):
            return (
                parsed.scheme or "https",
                parsed.netloc or "github.com",
                parts[0],
                parts[1],
                parts[2],
                parts[3],
            )
        raise ValueError(f"Invalid GitHub issue or pull request URL: {issue_url!r}")

    @staticmethod
    async def post_comment(
        credentials: GithubCredentials, issue_url: str, body_text: str
    ) -> tuple[int, str]:
        api = get_api(credentials)
        data = {"body": body_text}
        scheme, netloc, owner, repo, _kind, number = (
            GithubCommentBlock._parse_issue_or_pr_url(issue_url)
        )
        host = (urlparse(f"{scheme}://{netloc}").hostname or "").lower()
        if host == "api.github.com":
            comments_url = (
                f"{scheme}://{netloc}/repos/{owner}/{repo}/issues/{number}/comments"
            )
        else:
            comments_url = (
                f"{scheme}://{netloc}/{owner}/{repo}/issues/{number}/comments"
            )
        response = await api.post(comments_url, json=data)
        comment = response.json()
        return comment["id"], comment["html_url"]

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        id, url = await self.post_comment(
            credentials,
            input_data.issue_url,
            input_data.comment,
        )
        yield "id", id
        yield "url", url


class GithubReplyToCommentBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        issue_url: str = SchemaField(
            description="URL of the GitHub issue or pull request",
            placeholder="https://github.com/owner/repo/pull/1",
        )
        comment_id: int = SchemaField(
            description="ID of the comment to reply to",
        )
        body: str = SchemaField(
            description="Reply text to post",
            placeholder="Enter your reply",
        )
        comment_type: Literal["review", "issue"] = SchemaField(
            description=(
                "Type of comment being replied to: 'review' for inline PR review "
                "comments (posts a threaded reply), or 'issue' for issue/PR "
                "conversation comments (posts a new comment quoting the original "
                "and mentioning the author, as GitHub does not support native "
                "threading on conversation comments)."
            ),
            default="review",
        )

    class Output(BlockSchemaOutput):
        id: int = SchemaField(description="ID of the created reply comment")
        url: str = SchemaField(description="URL to the reply comment on GitHub")
        error: str = SchemaField(
            description="Error message if posting the reply failed"
        )

    def __init__(self):
        super().__init__(
            id="3194213e-7f18-4612-bef8-81c2c1d3b637",
            description=(
                "Replies to an existing GitHub comment. Supports threaded replies "
                "for inline PR review comments, and quoted @mention replies for "
                "issue or PR conversation comments (since GitHub has no native "
                "threading for conversation comments)."
            ),
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubReplyToCommentBlock.Input,
            output_schema=GithubReplyToCommentBlock.Output,
            test_input=[
                {
                    "issue_url": "https://github.com/owner/repo/pull/1",
                    "comment_id": 42,
                    "body": "Good catch, fixed.",
                    "comment_type": "review",
                    "credentials": TEST_CREDENTIALS_INPUT,
                },
                {
                    "issue_url": "https://github.com/owner/repo/issues/1",
                    "comment_id": 99,
                    "body": "Thanks for reporting!",
                    "comment_type": "issue",
                    "credentials": TEST_CREDENTIALS_INPUT,
                },
            ],
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("id", 1338),
                (
                    "url",
                    "https://github.com/owner/repo/pull/1#discussion_r1338",
                ),
                ("id", 1338),
                (
                    "url",
                    "https://github.com/owner/repo/pull/1#discussion_r1338",
                ),
            ],
            test_mock={
                "reply_to_comment": lambda *args, **kwargs: (
                    1338,
                    "https://github.com/owner/repo/pull/1#discussion_r1338",
                )
            },
            is_irreversible_action=True,
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    def _verify_comment_target(
        comment_target_url: str | None,
        owner: str,
        repo: str,
        number: str,
        comment_id: int,
    ) -> None:
        if not comment_target_url:
            return
        _s, _n, c_owner, c_repo, _c_kind, c_number = (
            GithubCommentBlock._parse_issue_or_pr_url(comment_target_url)
        )
        if (c_owner.lower(), c_repo.lower(), c_number) != (
            owner.lower(),
            repo.lower(),
            number,
        ):
            raise ValueError(
                f"Comment {comment_id} belongs to {c_owner}/{c_repo}#{c_number}, "
                f"not {owner}/{repo}#{number}."
            )

    @staticmethod
    async def reply_to_comment(
        credentials: GithubCredentials,
        issue_url: str,
        comment_id: int,
        body_text: str,
        comment_type: Literal["review", "issue"] = "review",
    ) -> tuple[int, str]:
        api = get_api(credentials, convert_urls=False)
        _scheme, _netloc, owner, repo, kind, number = (
            GithubCommentBlock._parse_issue_or_pr_url(issue_url)
        )

        if comment_type == "review":
            if kind != "pull":
                raise ValueError(
                    "Threaded review-comment replies require a pull request URL."
                )
            review_comment_url = (
                f"{GITHUB_API_URL}/repos/{owner}/{repo}/pulls/comments/{comment_id}"
            )
            target_resp = await api.get(review_comment_url)
            target_comment = target_resp.json()
            GithubReplyToCommentBlock._verify_comment_target(
                target_comment.get("pull_request_url"),
                owner,
                repo,
                number,
                comment_id,
            )
            root_comment_id = target_comment.get("in_reply_to_id") or comment_id
            endpoint = (
                f"{GITHUB_API_URL}/repos/{owner}/{repo}"
                f"/pulls/{number}/comments/{root_comment_id}/replies"
            )
            response = await api.post(endpoint, json={"body": body_text})
            comment = response.json()
            return comment["id"], comment["html_url"]

        # Conversation comments on issues/PRs are flat: quote original & @mention author
        orig_endpoint = (
            f"{GITHUB_API_URL}/repos/{owner}/{repo}/issues/comments/{comment_id}"
        )
        orig_resp = await api.get(orig_endpoint)
        orig_comment = orig_resp.json()
        GithubReplyToCommentBlock._verify_comment_target(
            orig_comment.get("issue_url"),
            owner,
            repo,
            number,
            comment_id,
        )
        orig_body = (orig_comment.get("body") or "").strip()
        author = (orig_comment.get("user") or {}).get("login")

        parts = []
        if orig_body:
            quoted = "\n".join(f"> {line}" for line in orig_body.splitlines())
            parts.append(quoted)
        if author:
            parts.append(f"@{author} {body_text}")
        else:
            parts.append(body_text)
        reply_body = "\n\n".join(parts)

        post_endpoint = (
            f"{GITHUB_API_URL}/repos/{owner}/{repo}/issues/{number}/comments"
        )
        response = await api.post(post_endpoint, json={"body": reply_body})
        comment = response.json()
        return comment["id"], comment["html_url"]

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        id, url = await self.reply_to_comment(
            credentials,
            input_data.issue_url,
            input_data.comment_id,
            input_data.body,
            input_data.comment_type,
        )
        yield "id", id
        yield "url", url


class GithubUpdateCommentBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        comment_url: str = SchemaField(
            description="URL of the GitHub comment",
            placeholder="https://github.com/owner/repo/issues/1#issuecomment-123456789",
            default="",
            advanced=False,
        )
        issue_url: str = SchemaField(
            description="URL of the GitHub issue or pull request",
            placeholder="https://github.com/owner/repo/issues/1",
            default="",
        )
        comment_id: str = SchemaField(
            description="ID of the GitHub comment",
            placeholder="123456789",
            default="",
        )
        comment: str = SchemaField(
            description="Comment to update",
            placeholder="Enter your comment",
        )

    class Output(BlockSchemaOutput):
        id: int = SchemaField(description="ID of the updated comment")
        url: str = SchemaField(description="URL to the comment on GitHub")
        error: str = SchemaField(
            description="Error message if the comment update failed"
        )

    def __init__(self):
        super().__init__(
            id="b3f4d747-10e3-4e69-8c51-f2be1d99c9a7",
            description="A block that updates an existing comment on a GitHub issue or pull request.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubUpdateCommentBlock.Input,
            output_schema=GithubUpdateCommentBlock.Output,
            test_input={
                "comment_url": "https://github.com/owner/repo/issues/1#issuecomment-123456789",
                "comment": "This is an updated comment.",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("id", 123456789),
                (
                    "url",
                    "https://github.com/owner/repo/issues/1#issuecomment-123456789",
                ),
            ],
            test_mock={
                "update_comment": lambda *args, **kwargs: (
                    123456789,
                    "https://github.com/owner/repo/issues/1#issuecomment-123456789",
                )
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def update_comment(
        credentials: GithubCredentials, comment_url: str, body_text: str
    ) -> tuple[int, str]:
        api = get_api(credentials, convert_urls=False)
        data = {"body": body_text}
        url = convert_comment_url_to_api_endpoint(comment_url)

        response = await api.patch(url, json=data)
        comment = response.json()
        return comment["id"], comment["html_url"]

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        if (
            not input_data.comment_url
            and input_data.comment_id
            and input_data.issue_url
        ):
            comment_id = input_data.comment_id
            if not (comment_id.isascii() and comment_id.isdigit()):
                raise ValueError("comment_id must be a number")
            parsed_url = urlparse(input_data.issue_url)
            path_parts = parsed_url.path.strip("/").split("/")
            owner, repo = path_parts[0], path_parts[1]

            input_data.comment_url = f"https://api.github.com/repos/{owner}/{repo}/issues/comments/{input_data.comment_id}"

        elif (
            not input_data.comment_url
            and not input_data.comment_id
            and input_data.issue_url
        ):
            raise ValueError(
                "Must provide either comment_url or comment_id and issue_url"
            )
        id, url = await self.update_comment(
            credentials,
            input_data.comment_url,
            input_data.comment,
        )
        yield "id", id
        yield "url", url


class GithubListCommentsBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        issue_url: str = SchemaField(
            description="URL of the GitHub issue or pull request",
            placeholder="https://github.com/owner/repo/issues/1",
        )
        limit: int = SchemaField(
            description="Maximum number of comments to fetch",
            default=100,
            ge=1,
            le=1000,
        )
        since: str = SchemaField(
            description="Only include comments updated after the given "
            "ISO 8601 timestamp",
            placeholder="2026-01-01T00:00:00Z",
            default="",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        class CommentItem(TypedDict):
            id: int
            body: str
            user: str
            url: str

        comment: CommentItem = SchemaField(
            title="Comment", description="Comments with their ID, body, user, and URL"
        )
        comments: list[CommentItem] = SchemaField(
            description="List of comments with their ID, body, user, and URL"
        )

    def __init__(self):
        super().__init__(
            id="c4b5fb63-0005-4a11-b35a-0c2467bd6b59",
            description="A block that retrieves all comments from a GitHub issue or pull request, including comment metadata and content.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubListCommentsBlock.Input,
            output_schema=GithubListCommentsBlock.Output,
            test_input={
                "issue_url": "https://github.com/owner/repo/issues/1",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                (
                    "comment",
                    {
                        "id": 123456789,
                        "body": "This is a test comment.",
                        "user": "test_user",
                        "url": "https://github.com/owner/repo/issues/1#issuecomment-123456789",
                    },
                ),
                (
                    "comments",
                    [
                        {
                            "id": 123456789,
                            "body": "This is a test comment.",
                            "user": "test_user",
                            "url": "https://github.com/owner/repo/issues/1#issuecomment-123456789",
                        }
                    ],
                ),
            ],
            test_mock={
                "list_comments": lambda *args, **kwargs: [
                    {
                        "id": 123456789,
                        "body": "This is a test comment.",
                        "user": "test_user",
                        "url": "https://github.com/owner/repo/issues/1#issuecomment-123456789",
                    }
                ]
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_comments(
        credentials: GithubCredentials, issue_url: str, limit: int, since: str
    ) -> list[Output.CommentItem]:
        parsed_url = urlparse(issue_url)
        path_parts = parsed_url.path.strip("/").split("/")

        owner = path_parts[0]
        repo = path_parts[1]

        # GitHub API uses 'issues' for both issues and pull requests when it comes to comments
        issue_number = path_parts[3]  # Whether 'issues/123' or 'pull/123'

        # Construct the proper API URL directly
        api_url = f"https://api.github.com/repos/{owner}/{repo}/issues/{issue_number}/comments"

        # Set convert_urls=False since we're already providing an API URL
        api = get_api(credentials, convert_urls=False)
        comments = await get_paginated(
            api,
            api_url,
            limit=limit,
            params={"since": since} if since else None,
        )
        parsed_comments: list[GithubListCommentsBlock.Output.CommentItem] = [
            {
                "id": comment["id"],
                "body": comment["body"],
                "user": comment["user"]["login"],
                "url": comment["html_url"],
            }
            for comment in comments
        ]
        return parsed_comments

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        comments = await self.list_comments(
            credentials,
            input_data.issue_url,
            input_data.limit,
            input_data.since,
        )
        for comment in comments:
            yield "comment", comment
        yield "comments", comments


class GithubMakeIssueBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        repo_url: str = SchemaField(
            description="URL of the GitHub repository",
            placeholder="https://github.com/owner/repo",
        )
        title: str = SchemaField(
            description="Title of the issue", placeholder="Enter the issue title"
        )
        body: str = SchemaField(
            description="Body of the issue", placeholder="Enter the issue body"
        )

    class Output(BlockSchemaOutput):
        number: int = SchemaField(description="Number of the created issue")
        url: str = SchemaField(description="URL of the created issue")
        error: str = SchemaField(
            description="Error message if the issue creation failed"
        )

    def __init__(self):
        super().__init__(
            id="691dad47-f494-44c3-a1e8-05b7990f2dab",
            description="A block that creates new issues on GitHub repositories with a title and body content.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubMakeIssueBlock.Input,
            output_schema=GithubMakeIssueBlock.Output,
            test_input={
                "repo_url": "https://github.com/owner/repo",
                "title": "Test Issue",
                "body": "This is a test issue.",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("number", 1),
                ("url", "https://github.com/owner/repo/issues/1"),
            ],
            test_mock={
                "create_issue": lambda *args, **kwargs: (
                    1,
                    "https://github.com/owner/repo/issues/1",
                )
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def create_issue(
        credentials: GithubCredentials, repo_url: str, title: str, body: str
    ) -> tuple[int, str]:
        api = get_api(credentials)
        data = {"title": title, "body": body}
        issues_url = repo_url + "/issues"
        response = await api.post(issues_url, json=data)
        issue = response.json()
        return issue["number"], issue["html_url"]

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        number, url = await self.create_issue(
            credentials,
            input_data.repo_url,
            input_data.title,
            input_data.body,
        )
        yield "number", number
        yield "url", url


class GithubReadIssueBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        issue_url: str = SchemaField(
            description="URL of the GitHub issue",
            placeholder="https://github.com/owner/repo/issues/1",
        )

    class Output(BlockSchemaOutput):
        title: str = SchemaField(description="Title of the issue")
        body: str = SchemaField(description="Body of the issue")
        user: str = SchemaField(description="User who created the issue")
        error: str = SchemaField(
            description="Error message if reading the issue failed"
        )

    def __init__(self):
        super().__init__(
            id="6443c75d-032a-4772-9c08-230c707c8acc",
            description="A block that retrieves information about a specific GitHub issue, including its title, body content, and creator.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubReadIssueBlock.Input,
            output_schema=GithubReadIssueBlock.Output,
            test_input={
                "issue_url": "https://github.com/owner/repo/issues/1",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("title", "Title of the issue"),
                ("body", "This is the body of the issue."),
                ("user", "username"),
            ],
            test_mock={
                "read_issue": lambda *args, **kwargs: (
                    "Title of the issue",
                    "This is the body of the issue.",
                    "username",
                )
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def read_issue(
        credentials: GithubCredentials, issue_url: str
    ) -> tuple[str, str, str]:
        api = get_api(credentials)
        response = await api.get(issue_url)
        data = response.json()
        title = data.get("title", "No title found")
        body = data.get("body", "No body content found")
        user = data.get("user", {}).get("login", "No user found")
        return title, body, user

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        title, body, user = await self.read_issue(
            credentials,
            input_data.issue_url,
        )
        if title:
            yield "title", title
        if body:
            yield "body", body
        if user:
            yield "user", user


class GithubListIssuesBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        repo_url: str = SchemaField(
            description="URL of the GitHub repository",
            placeholder="https://github.com/owner/repo",
        )
        state: Literal["open", "closed", "all"] = SchemaField(
            description="Only include issues in this state",
            default="open",
        )
        include_pull_requests: bool = SchemaField(
            description="Whether to also include pull requests in the results. "
            "The GitHub API considers every pull request an issue.",
            default=False,
        )
        labels: list[str] = SchemaField(
            description="Only include issues that have all of these labels",
            default_factory=list,
        )
        limit: int = SchemaField(
            description="Maximum number of issues to fetch",
            default=100,
            ge=1,
            le=1000,
        )
        assignee: str = SchemaField(
            description="Only include issues assigned to this user. "
            "Use 'none' for unassigned issues, or '*' for issues with any assignee.",
            default="",
            advanced=True,
        )
        creator: str = SchemaField(
            description="Only include issues created by this user",
            default="",
            advanced=True,
        )
        mentioned: str = SchemaField(
            description="Only include issues in which this user is mentioned",
            default="",
            advanced=True,
        )
        milestone: str = SchemaField(
            description="Only include issues in this milestone, by milestone number. "
            "Use 'none' for issues without a milestone, "
            "or '*' for issues with any milestone.",
            default="",
            advanced=True,
        )
        sort: Literal["created", "updated", "comments"] = SchemaField(
            description="What to sort the issues by",
            default="created",
            advanced=True,
        )
        direction: Literal["asc", "desc"] = SchemaField(
            description="Sort direction",
            default="desc",
            advanced=True,
        )
        since: str = SchemaField(
            description="Only include issues updated after the given "
            "ISO 8601 timestamp",
            placeholder="2026-01-01T00:00:00Z",
            default="",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        class IssueItem(TypedDict):
            title: str
            url: str

        issue: IssueItem = SchemaField(
            title="Issue", description="Issues with their title and URL"
        )
        issues: list[IssueItem] = SchemaField(
            description="List of issues with their title and URL"
        )

    def __init__(self):
        super().__init__(
            id="c215bfd7-0e57-4573-8f8c-f7d4963dcd74",
            description="A block that retrieves a list of issues from a GitHub repository with their titles and URLs.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubListIssuesBlock.Input,
            output_schema=GithubListIssuesBlock.Output,
            test_input={
                "repo_url": "https://github.com/owner/repo",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                (
                    "issues",
                    [
                        {
                            "title": "Issue 1",
                            "url": "https://github.com/owner/repo/issues/1",
                        }
                    ],
                ),
                (
                    "issue",
                    {
                        "title": "Issue 1",
                        "url": "https://github.com/owner/repo/issues/1",
                    },
                ),
            ],
            test_mock={
                "list_issues": lambda *args, **kwargs: [
                    {
                        "title": "Issue 1",
                        "url": "https://github.com/owner/repo/issues/1",
                    }
                ]
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_issues(
        credentials: GithubCredentials, input_data: Input
    ) -> list[Output.IssueItem]:
        api = get_api(credentials)
        params = {
            "state": input_data.state,
            "sort": input_data.sort,
            "direction": input_data.direction,
        }
        if input_data.labels:
            params["labels"] = ",".join(input_data.labels)
        if input_data.assignee:
            params["assignee"] = input_data.assignee
        if input_data.creator:
            params["creator"] = input_data.creator
        if input_data.mentioned:
            params["mentioned"] = input_data.mentioned
        if input_data.milestone:
            params["milestone"] = input_data.milestone
        if input_data.since:
            params["since"] = input_data.since

        data = await get_paginated(
            api,
            input_data.repo_url + "/issues",
            limit=input_data.limit,
            params=params,
            # The issues endpoint also returns pull requests, marked by the
            # presence of a "pull_request" key
            keep=(
                None
                if input_data.include_pull_requests
                else (lambda issue: "pull_request" not in issue)
            ),
        )
        issues: list[GithubListIssuesBlock.Output.IssueItem] = [
            {"title": issue["title"], "url": issue["html_url"]} for issue in data
        ]
        return issues

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        issues = await self.list_issues(credentials, input_data)
        yield "issues", issues
        for issue in issues:
            yield "issue", issue


class GithubAddLabelBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        issue_url: str = SchemaField(
            description="URL of the GitHub issue or pull request",
            placeholder="https://github.com/owner/repo/issues/1",
        )
        label: str = SchemaField(
            description="Label to add to the issue or pull request",
            placeholder="Enter the label",
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(description="Status of the label addition operation")
        error: str = SchemaField(
            description="Error message if the label addition failed"
        )

    def __init__(self):
        super().__init__(
            id="98bd6b77-9506-43d5-b669-6b9733c4b1f1",
            description="A block that adds a label to a GitHub issue or pull request for categorization and organization.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubAddLabelBlock.Input,
            output_schema=GithubAddLabelBlock.Output,
            test_input={
                "issue_url": "https://github.com/owner/repo/issues/1",
                "label": "bug",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("status", "Label added successfully")],
            test_mock={"add_label": lambda *args, **kwargs: "Label added successfully"},
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def add_label(
        credentials: GithubCredentials, issue_url: str, label: str
    ) -> str:
        api = get_api(credentials)
        data = {"labels": [label]}
        await api.post(_issue_labels_url(issue_url), json=data)
        return "Label added successfully"

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        status = await self.add_label(
            credentials,
            input_data.issue_url,
            input_data.label,
        )
        yield "status", status


class GithubRemoveLabelBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        issue_url: str = SchemaField(
            description="URL of the GitHub issue or pull request",
            placeholder="https://github.com/owner/repo/issues/1",
        )
        label: str = SchemaField(
            description="Label to remove from the issue or pull request",
            placeholder="Enter the label",
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(description="Status of the label removal operation")
        error: str = SchemaField(
            description="Error message if the label removal failed"
        )

    def __init__(self):
        super().__init__(
            id="78f050c5-3e3a-48c0-9e5b-ef1ceca5589c",
            description="A block that removes a label from a GitHub issue or pull request.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubRemoveLabelBlock.Input,
            output_schema=GithubRemoveLabelBlock.Output,
            test_input={
                "issue_url": "https://github.com/owner/repo/issues/1",
                "label": "bug",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("status", "Label removed successfully")],
            test_mock={
                "remove_label": lambda *args, **kwargs: "Label removed successfully"
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def remove_label(
        credentials: GithubCredentials, issue_url: str, label: str
    ) -> str:
        # An empty name, "." and ".." would address the labels collection, and
        # deleting that removes every label.
        if label in ("", ".", ".."):
            raise ValueError(f"Invalid label name: {label!r}")
        api = get_api(credentials)
        label_url = f"{_issue_labels_url(issue_url)}/{quote(label, safe='')}"
        await api.delete(label_url)
        return "Label removed successfully"

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        status = await self.remove_label(
            credentials,
            input_data.issue_url,
            input_data.label,
        )
        yield "status", status


class GithubAssignIssueBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        issue_url: str = SchemaField(
            description="URL of the GitHub issue",
            placeholder="https://github.com/owner/repo/issues/1",
        )
        assignee: str = SchemaField(
            description="Username to assign to the issue",
            placeholder="Enter the username",
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(
            description="Status of the issue assignment operation"
        )
        error: str = SchemaField(
            description="Error message if the issue assignment failed"
        )

    def __init__(self):
        super().__init__(
            id="90507c72-b0ff-413a-886a-23bbbd66f542",
            description="A block that assigns a GitHub user to an issue for task ownership and tracking.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubAssignIssueBlock.Input,
            output_schema=GithubAssignIssueBlock.Output,
            test_input={
                "issue_url": "https://github.com/owner/repo/issues/1",
                "assignee": "username1",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("status", "Issue assigned successfully")],
            test_mock={
                "assign_issue": lambda *args, **kwargs: "Issue assigned successfully"
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def assign_issue(
        credentials: GithubCredentials,
        issue_url: str,
        assignee: str,
    ) -> str:
        api = get_api(credentials)
        assignees_url = issue_url + "/assignees"
        data = {"assignees": [assignee]}
        await api.post(assignees_url, json=data)
        return "Issue assigned successfully"

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        status = await self.assign_issue(
            credentials,
            input_data.issue_url,
            input_data.assignee,
        )
        yield "status", status


class GithubUnassignIssueBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        issue_url: str = SchemaField(
            description="URL of the GitHub issue",
            placeholder="https://github.com/owner/repo/issues/1",
        )
        assignee: str = SchemaField(
            description="Username to unassign from the issue",
            placeholder="Enter the username",
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(
            description="Status of the issue unassignment operation"
        )
        error: str = SchemaField(
            description="Error message if the issue unassignment failed"
        )

    def __init__(self):
        super().__init__(
            id="d154002a-38f4-46c2-962d-2488f2b05ece",
            description="A block that removes a user's assignment from a GitHub issue.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubUnassignIssueBlock.Input,
            output_schema=GithubUnassignIssueBlock.Output,
            test_input={
                "issue_url": "https://github.com/owner/repo/issues/1",
                "assignee": "username1",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("status", "Issue unassigned successfully")],
            test_mock={
                "unassign_issue": lambda *args, **kwargs: "Issue unassigned successfully"
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def unassign_issue(
        credentials: GithubCredentials,
        issue_url: str,
        assignee: str,
    ) -> str:
        api = get_api(credentials)
        assignees_url = issue_url + "/assignees"
        data = {"assignees": [assignee]}
        await api.delete(assignees_url, json=data)
        return "Issue unassigned successfully"

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        status = await self.unassign_issue(
            credentials,
            input_data.issue_url,
            input_data.assignee,
        )
        yield "status", status
