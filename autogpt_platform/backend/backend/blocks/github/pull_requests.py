import re
from typing import Literal
from urllib.parse import parse_qs, urlsplit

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

from ._api import MAX_BLOCK_OUTPUT_BYTES, encoded_size, get_api, get_paginated
from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    GithubCredentials,
    GithubCredentialsField,
    GithubCredentialsInput,
)

MergeMethod = Literal["merge", "squash", "rebase"]


class GithubListPullRequestsBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        repo_url: str = SchemaField(
            description="URL of the GitHub repository",
            placeholder="https://github.com/owner/repo",
        )
        state: Literal["open", "closed", "all"] = SchemaField(
            description="Only include pull requests in this state",
            default="open",
        )
        base: str = SchemaField(
            description="Only include pull requests targeting this base branch",
            placeholder="main",
            default="",
        )
        limit: int = SchemaField(
            description="Maximum number of pull requests to fetch",
            default=100,
            ge=1,
            le=1000,
        )
        head: str = SchemaField(
            description="Only include pull requests from this head branch. "
            "Format: 'user:branch' or 'org:branch'.",
            placeholder="octocat:feature-branch",
            default="",
            advanced=True,
        )
        sort: Literal["created", "updated", "popularity", "long-running"] = SchemaField(
            description="What to sort the pull requests by",
            default="created",
            advanced=True,
        )
        direction: Literal["asc", "desc"] = SchemaField(
            description="Sort direction",
            default="desc",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        class PRItem(TypedDict):
            title: str
            url: str

        pull_request: PRItem = SchemaField(
            title="Pull Request", description="PRs with their title and URL"
        )
        pull_requests: list[PRItem] = SchemaField(
            description="List of pull requests with their title and URL"
        )
        error: str = SchemaField(
            description="Error message if listing pull requests failed"
        )

    def __init__(self):
        super().__init__(
            id="ffef3c4c-6cd0-48dd-817d-459f975219f4",
            description="This block lists all pull requests for a specified GitHub repository.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubListPullRequestsBlock.Input,
            output_schema=GithubListPullRequestsBlock.Output,
            test_input={
                "repo_url": "https://github.com/owner/repo",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                (
                    "pull_requests",
                    [
                        {
                            "title": "Pull request 1",
                            "url": "https://github.com/owner/repo/pull/1",
                        }
                    ],
                ),
                (
                    "pull_request",
                    {
                        "title": "Pull request 1",
                        "url": "https://github.com/owner/repo/pull/1",
                    },
                ),
            ],
            test_mock={
                "list_prs": lambda *args, **kwargs: [
                    {
                        "title": "Pull request 1",
                        "url": "https://github.com/owner/repo/pull/1",
                    }
                ]
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_prs(
        credentials: GithubCredentials, input_data: Input
    ) -> list[Output.PRItem]:
        api = get_api(credentials)
        params = {
            "state": input_data.state,
            "sort": input_data.sort,
            "direction": input_data.direction,
        }
        if input_data.base:
            params["base"] = input_data.base
        if input_data.head:
            params["head"] = input_data.head

        data = await get_paginated(
            api,
            input_data.repo_url + "/pulls",
            limit=input_data.limit,
            params=params,
        )
        pull_requests: list[GithubListPullRequestsBlock.Output.PRItem] = [
            {"title": pr["title"], "url": pr["html_url"]} for pr in data
        ]
        return pull_requests

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        pull_requests = await self.list_prs(credentials, input_data)
        yield "pull_requests", pull_requests
        for pr in pull_requests:
            yield "pull_request", pr


class GithubMakePullRequestBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        repo_url: str = SchemaField(
            description="URL of the GitHub repository",
            placeholder="https://github.com/owner/repo",
        )
        title: str = SchemaField(
            description="Title of the pull request",
            placeholder="Enter the pull request title",
        )
        body: str = SchemaField(
            description="Body of the pull request",
            placeholder="Enter the pull request body",
        )
        head: str = SchemaField(
            description=(
                "The name of the branch where your changes are implemented. "
                "For cross-repository pull requests in the same network, "
                "namespace head with a user like this: username:branch."
            ),
            placeholder="Enter the head branch",
        )
        base: str = SchemaField(
            description="The name of the branch you want the changes pulled into.",
            placeholder="Enter the base branch",
        )

    class Output(BlockSchemaOutput):
        number: int = SchemaField(description="Number of the created pull request")
        url: str = SchemaField(description="URL of the created pull request")
        error: str = SchemaField(
            description="Error message if the pull request creation failed"
        )

    def __init__(self):
        super().__init__(
            id="dfb987f8-f197-4b2e-bf19-111812afd692",
            description="This block creates a new pull request on a specified GitHub repository.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubMakePullRequestBlock.Input,
            output_schema=GithubMakePullRequestBlock.Output,
            test_input={
                "repo_url": "https://github.com/owner/repo",
                "title": "Test Pull Request",
                "body": "This is a test pull request.",
                "head": "feature-branch",
                "base": "main",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("number", 1),
                ("url", "https://github.com/owner/repo/pull/1"),
            ],
            test_mock={
                "create_pr": lambda *args, **kwargs: (
                    1,
                    "https://github.com/owner/repo/pull/1",
                )
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def create_pr(
        credentials: GithubCredentials,
        repo_url: str,
        title: str,
        body: str,
        head: str,
        base: str,
    ) -> tuple[int, str]:
        api = get_api(credentials)
        pulls_url = repo_url + "/pulls"
        data = {"title": title, "body": body, "head": head, "base": base}
        response = await api.post(pulls_url, json=data)
        pr_data = response.json()
        return pr_data["number"], pr_data["html_url"]

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        try:
            number, url = await self.create_pr(
                credentials,
                input_data.repo_url,
                input_data.title,
                input_data.body,
                input_data.head,
                input_data.base,
            )
            yield "number", number
            yield "url", url
        except Exception as e:
            yield "error", str(e)


TEST_PR_PAYLOAD = {
    "title": "Title of the pull request",
    "body": "This is the body of the pull request.",
    "user": {"login": "username"},
    "draft": False,
    "mergeable": True,
    "mergeable_state": "clean",
    "head": {
        "ref": "feature-branch",
        "sha": "head-commit",
        "repo": {"full_name": "someone/repo"},
    },
    "base": {
        "ref": "main",
        "sha": "base-commit",
        "repo": {"full_name": "owner/repo"},
    },
}


# GitHub's list-files endpoint returns at most 3000 files for a pull request.
MAX_PR_FILES = 3000
_PR_TOO_MANY_FILES = (
    f"The pull request changes more than {MAX_PR_FILES:,} files, the most "
    "GitHub lists, so its changes can't be read in full. Turn off Include PR "
    "Changes."
)
# The revision checks below slice the files into pages of this size, which
# matches what get_paginated asks for as long as MAX_PR_FILES is at least this.
_PR_PAGE_SIZE = 100
_PR_CHANGED = "The pull request changed while reading its files. Retry the block."
_PR_NO_REVISION = (
    "GitHub did not say which commit the pull request's files are from, "
    "so its changes can't be read."
)
_PR_TOO_LARGE = (
    "Pull request changes are too large to return: with the other outputs "
    f"they pass the block's {MAX_BLOCK_OUTPUT_BYTES // 2**20} MiB output limit. "
    "Turn off Include PR Changes."
)
# The diff's files are joined with this, which JSON-encodes as 4 bytes.
_PATCH_SEPARATOR = "\n\n"


def _file_patch(file: dict) -> str:
    """One file's patch text, with --- and +++ headers naming its old and
    new paths."""
    status: str = file.get("status", "")
    diff: str = file.get("patch", "")
    if status != "removed":
        is_filename: str = file.get("filename", "")
        was_filename: str = (
            file.get("previous_filename", is_filename) if status != "added" else ""
        )
    else:
        is_filename = ""
        was_filename = file.get("filename", "")

    patch_header = ""
    if was_filename:
        patch_header += f"--- {was_filename}\n"
    if is_filename:
        patch_header += f"+++ {is_filename}\n"
    return patch_header + diff


class GithubReadPullRequestBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        pr_url: str = SchemaField(
            description="URL of the GitHub pull request",
            placeholder="https://github.com/owner/repo/pull/1",
        )
        include_pr_changes: bool = SchemaField(
            description="Whether to include the changes made in the pull request",
            default=False,
            advanced=False,
        )

    class Output(BlockSchemaOutput):
        title: str = SchemaField(description="Title of the pull request")
        body: str = SchemaField(description="Body of the pull request")
        author: str = SchemaField(description="User who created the pull request")
        changes: str = SchemaField(
            description="Changes made in the pull request, as one diff of its "
            f"files (at most {MAX_PR_FILES:,}; a larger pull request is "
            "refused). GitHub lists the files in pages. Every changed or added "
            "file is checked against pull_request.head.sha and the head and "
            "base are read again at the end, but this is not an atomic "
            "snapshot: a push or base change undone during the read can go "
            "unnoticed, and the pull request can move after it. Approving or "
            "merging with the GitHub blocks does not check the commit, so read "
            "the pull request again just before and compare "
            "pull_request.head.sha."
        )
        pull_request: dict = SchemaField(
            description="The full pull request object from the API, including "
            "head/base refs (with fork repo and branch name for cross-repo PRs), "
            "mergeability (mergeable, mergeable_state, rebaseable), draft state, "
            "review/comment counts, labels, milestone, and diff/commit stats."
        )
        head_branch: str = SchemaField(
            description="Name of the branch the PR is created from (the head "
            "branch). For cross-repo PRs, this branch lives in the fork — see "
            "pull_request.head.repo for the fork's URL."
        )
        target_branch: str = SchemaField(
            description="Name of the branch the PR targets (the base branch)"
        )
        error: str = SchemaField(
            description="Error message if reading the pull request failed"
        )

    def __init__(self):
        super().__init__(
            id="bf94b2a4-1a30-4600-a783-a8a44ee31301",
            description="This block reads the body, title, user, changes, and full "
            "raw object of a specified GitHub pull request.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubReadPullRequestBlock.Input,
            output_schema=GithubReadPullRequestBlock.Output,
            test_input={
                "pr_url": "https://github.com/owner/repo/pull/1",
                "include_pr_changes": True,
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("title", "Title of the pull request"),
                ("body", "This is the body of the pull request."),
                ("author", "username"),
                ("pull_request", TEST_PR_PAYLOAD),
                ("head_branch", "feature-branch"),
                ("target_branch", "main"),
                ("changes", "List of changes made in the pull request."),
            ],
            test_mock={
                "read_pr": lambda *args, **kwargs: TEST_PR_PAYLOAD,
                "read_pr_changes": lambda *args, **kwargs: "List of changes made in the pull request.",
            },
            effect=BlockEffect.READ,
        )

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        pull_request = await self.read_pr(
            credentials,
            input_data.pr_url,
        )
        # Metadata comes from one response, so send it before the optional
        # diff read. A failed diff read then still leaves the metadata
        # outputs downstream.
        title, body, author = self._pr_summary(pull_request)
        yield "title", title
        yield "body", body
        yield "author", author
        yield "pull_request", pull_request
        yield "head_branch", pull_request.get("head", {}).get("ref", "")
        yield "target_branch", pull_request.get("base", {}).get("ref", "")

        if not input_data.include_pr_changes:
            return
        head_sha = (pull_request.get("head") or {}).get("sha")
        if not head_sha:
            raise ValueError(_PR_NO_REVISION)
        changed_files = pull_request.get("changed_files")
        # The output limit applies to all outputs as JSON, so the diff gets
        # what the metadata already sent leaves of it.
        sent = encoded_size(
            {
                "title": [title],
                "body": [body],
                "author": [author],
                "pull_request": [pull_request],
                "head_branch": [pull_request.get("head", {}).get("ref", "")],
                "target_branch": [pull_request.get("base", {}).get("ref", "")],
                "changes": [""],
            }
        )
        changes = await self.read_pr_changes(
            credentials,
            input_data.pr_url,
            head_sha=head_sha,
            changed_files=changed_files,
            max_encoded_bytes=MAX_BLOCK_OUTPUT_BYTES - sent,
        )
        # The files endpoint pages by PR number, not revision. Check both
        # ends of the comparison before sending the changes downstream.
        # This is not an atomic snapshot (see read_pr_changes).
        latest = await self.read_pr(credentials, input_data.pr_url)
        for side in ("head", "base"):
            sha = (pull_request.get(side) or {}).get("sha")
            if not sha or sha != (latest.get(side) or {}).get("sha"):
                raise ValueError(_PR_CHANGED)
        yield "changes", changes

    @staticmethod
    async def read_pr(credentials: GithubCredentials, pr_url: str) -> dict:
        api = get_api(credentials)
        pr_api_url = prepare_pr_api_url(pr_url=pr_url, path="").rstrip("/")
        response = await api.get(pr_api_url)
        return response.json()

    @staticmethod
    def _pr_summary(pull_request: dict) -> tuple[str, str, str]:
        # GitHub returns an explicit `"body": null` for PRs with no description,
        # so `.get(..., default)` alone won't catch it — `or` does.
        title = pull_request.get("title") or "No title found"
        body = pull_request.get("body") or "No body content found"
        author = (pull_request.get("user") or {}).get("login") or "Unknown author"
        return title, body, author

    @staticmethod
    async def read_pr_changes(
        credentials: GithubCredentials,
        pr_url: str,
        *,
        head_sha: str,
        changed_files: int | None,
        max_encoded_bytes: int,
    ) -> str:
        """The diff of the pull request's files. Refused once the diff,
        JSON-encoded, would take more than `max_encoded_bytes`."""
        # GitHub lists only the first MAX_PR_FILES files, so a larger PR's
        # diff would be silently partial.
        if changed_files is not None and changed_files > MAX_PR_FILES:
            raise ValueError(_PR_TOO_MANY_FILES)
        api = get_api(credentials)
        files_url = prepare_pr_api_url(pr_url=pr_url, path="files")
        # Count the diff's encoded size as pages arrive, so an oversized PR is
        # refused before the rest of its pages are fetched and held. JSON
        # escapes each character on its own, so the joined diff's encoded size
        # is the sum of its parts' (each without its two quotes).
        size = 0
        patches: list[str] = []

        def check_size(page: list[dict]) -> None:
            nonlocal size
            for file in page:
                patch = _file_patch(file)
                if patches:
                    size += encoded_size(_PATCH_SEPARATOR) - 2
                size += encoded_size(patch) - 2
                patches.append(patch)
            if size > max_encoded_bytes:
                raise ValueError(_PR_TOO_LARGE)

        files = await get_paginated(
            api,
            files_url,
            limit=MAX_PR_FILES,
            max_page_size=_PR_PAGE_SIZE,
            on_page=check_size,
        )
        if changed_files is None and len(files) >= MAX_PR_FILES:
            raise ValueError(_PR_TOO_MANY_FILES)
        if changed_files is not None and len(files) != changed_files:
            raise ValueError(_PR_CHANGED)
        # A force-push can be reverted before the final metadata read. Each
        # surviving file's content link identifies the revision of its page.
        # Deletions link to the old contents, so recheck any page consisting
        # entirely of deletions when joining multiple pages.
        #
        # These checks catch most changes made during the read, but they are
        # not an atomic snapshot. The deletion-page recheck compares two
        # responses with each other, not with head_sha, so a force-push that
        # is reverted before the final metadata read (A to B to A) can still
        # pass if both responses come from B. A base retarget that is undone
        # before that read can pass the same way. A successful result is not
        # proof that every page came from one revision.
        for start in range(0, len(files), _PR_PAGE_SIZE):
            page = files[start : start + _PR_PAGE_SIZE]
            surviving = [f for f in page if f.get("status") != "removed"]
            for file in surviving:
                contents_url = file.get("contents_url")
                if not contents_url:
                    raise ValueError(_PR_NO_REVISION)
                if parse_qs(urlsplit(contents_url).query).get("ref") != [head_sha]:
                    raise ValueError(_PR_CHANGED)
            if not surviving and len(files) > _PR_PAGE_SIZE:
                verified = await get_paginated(
                    api,
                    files_url,
                    limit=_PR_PAGE_SIZE,
                    start_page=start // _PR_PAGE_SIZE + 1,
                )
                if verified != page:
                    raise ValueError(_PR_CHANGED)
        return _PATCH_SEPARATOR.join(patches)


class GithubAssignPRReviewerBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        pr_url: str = SchemaField(
            description="URL of the GitHub pull request",
            placeholder="https://github.com/owner/repo/pull/1",
        )
        reviewer: str = SchemaField(
            description="Username of the reviewer to assign",
            placeholder="Enter the reviewer's username",
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(
            description="Status of the reviewer assignment operation"
        )
        error: str = SchemaField(
            description="Error message if the reviewer assignment failed"
        )

    def __init__(self):
        super().__init__(
            id="c0d22c5e-e688-43e3-ba43-d5faba7927fd",
            description="This block assigns a reviewer to a specified GitHub pull request.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubAssignPRReviewerBlock.Input,
            output_schema=GithubAssignPRReviewerBlock.Output,
            test_input={
                "pr_url": "https://github.com/owner/repo/pull/1",
                "reviewer": "reviewer_username",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("status", "Reviewer assigned successfully")],
            test_mock={
                "assign_reviewer": lambda *args, **kwargs: "Reviewer assigned successfully"
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def assign_reviewer(
        credentials: GithubCredentials, pr_url: str, reviewer: str
    ) -> str:
        api = get_api(credentials)
        reviewers_url = prepare_pr_api_url(pr_url=pr_url, path="requested_reviewers")
        data = {"reviewers": [reviewer]}
        await api.post(reviewers_url, json=data)
        return "Reviewer assigned successfully"

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        try:
            status = await self.assign_reviewer(
                credentials,
                input_data.pr_url,
                input_data.reviewer,
            )
            yield "status", status
        except Exception as e:
            yield "error", str(e)


class GithubUnassignPRReviewerBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        pr_url: str = SchemaField(
            description="URL of the GitHub pull request",
            placeholder="https://github.com/owner/repo/pull/1",
        )
        reviewer: str = SchemaField(
            description="Username of the reviewer to unassign",
            placeholder="Enter the reviewer's username",
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(
            description="Status of the reviewer unassignment operation"
        )
        error: str = SchemaField(
            description="Error message if the reviewer unassignment failed"
        )

    def __init__(self):
        super().__init__(
            id="9637945d-c602-4875-899a-9c22f8fd30de",
            description="This block unassigns a reviewer from a specified GitHub pull request.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubUnassignPRReviewerBlock.Input,
            output_schema=GithubUnassignPRReviewerBlock.Output,
            test_input={
                "pr_url": "https://github.com/owner/repo/pull/1",
                "reviewer": "reviewer_username",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("status", "Reviewer unassigned successfully")],
            test_mock={
                "unassign_reviewer": lambda *args, **kwargs: "Reviewer unassigned successfully"
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def unassign_reviewer(
        credentials: GithubCredentials, pr_url: str, reviewer: str
    ) -> str:
        api = get_api(credentials)
        reviewers_url = prepare_pr_api_url(pr_url=pr_url, path="requested_reviewers")
        data = {"reviewers": [reviewer]}
        await api.delete(reviewers_url, json=data)
        return "Reviewer unassigned successfully"

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        try:
            status = await self.unassign_reviewer(
                credentials,
                input_data.pr_url,
                input_data.reviewer,
            )
            yield "status", status
        except Exception as e:
            yield "error", str(e)


# A PR accumulates one review event per comment round, so scan well past the
# reviewer count to be sure the latest state of each reviewer is seen.
MAX_REVIEWS_SCANNED = 500


class GithubListPRReviewersBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        pr_url: str = SchemaField(
            description="URL of the GitHub pull request",
            placeholder="https://github.com/owner/repo/pull/1",
        )
        include_past_reviewers: bool = SchemaField(
            description="Also include users who have already submitted a review, "
            "in addition to users whose review request is pending",
            default=False,
        )

    class Output(BlockSchemaOutput):
        class ReviewerItem(TypedDict):
            username: str
            url: str
            review_requested: bool
            has_reviewed: bool
            review_state: str

        reviewer: ReviewerItem = SchemaField(
            title="Reviewer",
            description="Reviewers with their username, profile URL, "
            "and review status.",
        )
        reviewers: list[ReviewerItem] = SchemaField(
            description="List of reviewers with their username, profile URL, "
            "and review status"
        )
        error: str = SchemaField(
            description="Error message if listing reviewers failed"
        )

    def __init__(self):
        super().__init__(
            id="2646956e-96d5-4754-a3df-034017e7ed96",
            description="This block lists the requested reviewers for a specified "
            "GitHub pull request, optionally including users who have already "
            "submitted a review.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubListPRReviewersBlock.Input,
            output_schema=GithubListPRReviewersBlock.Output,
            test_input={
                "pr_url": "https://github.com/owner/repo/pull/1",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                (
                    "reviewers",
                    [
                        {
                            "username": "reviewer1",
                            "url": "https://github.com/reviewer1",
                            "review_requested": True,
                            "has_reviewed": False,
                            "review_state": "",
                        }
                    ],
                ),
                (
                    "reviewer",
                    {
                        "username": "reviewer1",
                        "url": "https://github.com/reviewer1",
                        "review_requested": True,
                        "has_reviewed": False,
                        "review_state": "",
                    },
                ),
            ],
            test_mock={
                "list_reviewers": lambda *args, **kwargs: [
                    {
                        "username": "reviewer1",
                        "url": "https://github.com/reviewer1",
                        "review_requested": True,
                        "has_reviewed": False,
                        "review_state": "",
                    }
                ]
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_reviewers(
        credentials: GithubCredentials, pr_url: str, include_past_reviewers: bool
    ) -> list[Output.ReviewerItem]:
        api = get_api(credentials)
        reviewers_url = prepare_pr_api_url(pr_url=pr_url, path="requested_reviewers")
        response = await api.get(reviewers_url)
        data = response.json()
        reviewers: list[GithubListPRReviewersBlock.Output.ReviewerItem] = [
            {
                "username": reviewer["login"],
                "url": reviewer["html_url"],
                "review_requested": True,
                "has_reviewed": False,
                "review_state": "",
            }
            for reviewer in data.get("users", [])
        ]
        if not include_past_reviewers:
            return reviewers

        reviews_url = prepare_pr_api_url(pr_url=pr_url, path="reviews")
        reviews = await get_paginated(api, reviews_url, limit=MAX_REVIEWS_SCANNED)
        reviewers_by_username = {r["username"]: r for r in reviewers}
        for review in reviews:
            # PENDING reviews are drafts that haven't been submitted yet
            if review["state"] == "PENDING":
                continue
            # Reviews by deleted accounts come back with a null user
            if not (user := review.get("user")):
                continue
            if user["login"] not in reviewers_by_username:
                reviewer: GithubListPRReviewersBlock.Output.ReviewerItem = {
                    "username": user["login"],
                    "url": user["html_url"],
                    "review_requested": False,
                    "has_reviewed": True,
                    "review_state": review["state"],
                }
                reviewers.append(reviewer)
                reviewers_by_username[user["login"]] = reviewer
            else:
                reviewers_by_username[user["login"]].update(
                    has_reviewed=True, review_state=review["state"]
                )
        return reviewers

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        reviewers = await self.list_reviewers(
            credentials,
            input_data.pr_url,
            input_data.include_past_reviewers,
        )
        yield "reviewers", reviewers
        for reviewer in reviewers:
            yield "reviewer", reviewer


class GithubMergePullRequestBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        pr_url: str = SchemaField(
            description="URL of the GitHub pull request",
            placeholder="https://github.com/owner/repo/pull/1",
        )
        merge_method: MergeMethod = SchemaField(
            description="Merge method to use: merge, squash, or rebase",
            default="merge",
        )
        commit_title: str = SchemaField(
            description="Title for the merge commit (optional, used for merge and squash)",
            default="",
        )
        commit_message: str = SchemaField(
            description="Message for the merge commit (optional, used for merge and squash)",
            default="",
        )

    class Output(BlockSchemaOutput):
        sha: str = SchemaField(description="SHA of the merge commit")
        merged: bool = SchemaField(description="Whether the PR was merged")
        message: str = SchemaField(description="Merge status message")
        error: str = SchemaField(description="Error message if the merge failed")

    def __init__(self):
        super().__init__(
            id="77456c22-33d8-4fd4-9eef-50b46a35bb48",
            description="This block merges a pull request using merge, squash, or rebase.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubMergePullRequestBlock.Input,
            output_schema=GithubMergePullRequestBlock.Output,
            test_input={
                "pr_url": "https://github.com/owner/repo/pull/1",
                "merge_method": "squash",
                "commit_title": "",
                "commit_message": "",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("sha", "abc123"),
                ("merged", True),
                ("message", "Pull Request successfully merged"),
            ],
            test_mock={
                "merge_pr": lambda *args, **kwargs: (
                    "abc123",
                    True,
                    "Pull Request successfully merged",
                )
            },
            effect=BlockEffect.EXTERNAL,
        )

    @staticmethod
    async def merge_pr(
        credentials: GithubCredentials,
        pr_url: str,
        merge_method: MergeMethod,
        commit_title: str,
        commit_message: str,
    ) -> tuple[str, bool, str]:
        api = get_api(credentials)
        merge_url = prepare_pr_api_url(pr_url=pr_url, path="merge")
        data: dict[str, str] = {"merge_method": merge_method}
        if commit_title:
            data["commit_title"] = commit_title
        if commit_message:
            data["commit_message"] = commit_message
        response = await api.put(merge_url, json=data)
        result = response.json()
        return result["sha"], result["merged"], result["message"]

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:
        try:
            sha, merged, message = await self.merge_pr(
                credentials,
                input_data.pr_url,
                input_data.merge_method,
                input_data.commit_title,
                input_data.commit_message,
            )
            yield "sha", sha
            yield "merged", merged
            yield "message", message
        except Exception as e:
            yield "error", str(e)


def prepare_pr_api_url(pr_url: str, path: str) -> str:
    # Pattern to capture the base repository URL and the pull request number
    pattern = r"^(?:(https?)://)?([^/]+/[^/]+/[^/]+)/pull/(\d+)"
    match = re.match(pattern, pr_url)
    if not match:
        return pr_url

    scheme, base_url, pr_number = match.groups()
    return f"{scheme or 'https'}://{base_url}/pulls/{pr_number}/{path}"
