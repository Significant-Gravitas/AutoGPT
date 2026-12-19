---
description: Blocks for writing and reading posts on a WordPress.com site or a self-hosted site connected through Jetpack, using WordPress.com's sign-in.
layout:
  description:
    visible: false
---

# Wordpress Blog
<!-- MANUAL: file_description -->
Blocks for writing and reading posts on a WordPress.com site or a self-hosted site connected through Jetpack, using WordPress.com's sign-in. Self-hosted AutoGPT needs a WordPress.com app first (`WORDPRESS_CLIENT_ID` and `WORDPRESS_CLIENT_SECRET`); without them these blocks are left out.
<!-- END MANUAL -->

## Word Press Create Post

### What it is
Create a new post on WordPress.com or Jetpack sites

### How it works
<!-- MANUAL: how_it_works -->
Sends the post to the WordPress.com REST API (`/rest/v1.1/sites/{site}/posts/new`) for the site you name, by domain or ID. The post is published unless you ask for a draft; images listed under media URLs are sideloaded and attached. It returns the new post's ID, its full and short links, and the post's fields as the block reads them from the API's answer. Fields outside those, such as the `media_errors` WordPress reports for an image it could not sideload, are not passed on.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| site | Site ID or domain (e.g., 'myblog.wordpress.com' or '123456789') | str | Yes |
| title | The post title | str | Yes |
| content | The post content (HTML supported) | str | Yes |
| excerpt | An optional post excerpt/summary | str | No |
| slug | The URL slug for the post (auto-generated if not provided) | str | No |
| author | Username or ID of the author (defaults to authenticated user) | str | No |
| categories | List of category names or IDs | List[str] | No |
| tags | List of tag names or IDs | List[str] | No |
| featured_image | Post ID of an existing attachment to set as featured image | str | No |
| media_urls | URLs of images to sideload and attach to the post | List[str] | No |
| publish_as_draft | If True, publishes the post as a draft. If False, publishes it publicly. | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| site | The site ID or domain (pass-through for chaining with other blocks) | str |
| post_id | The ID of the created post | int |
| post_url | The full URL of the created post | str |
| short_url | The shortened wp.me URL | str |
| post_data | Complete post data returned by API | Dict[str, Any] |

### Possible use case
<!-- MANUAL: use_case -->
**Publishing a Weekly Roundup**: Post the summary a workflow wrote from the week's news straight to your blog.

**Drafts for Review**: Save a generated article as a draft so an editor can check it before it goes live.

**Announcing a Release**: Publish release notes with their screenshots attached when a new version ships.
<!-- END MANUAL -->

---

## Word Press Get All Posts

### What it is
Fetch all posts from WordPress.com or Jetpack sites

### How it works
<!-- MANUAL: how_it_works -->
Reads the site's posts from the WordPress.com REST API, up to 100 at a time, optionally only those with one status such as drafts. Offset skips posts for paging. It returns the total the site holds, the list, and each post on its own so a workflow can handle them one by one.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| site | Site ID or domain (e.g., 'myblog.wordpress.com' or '123456789') | str | Yes |
| status | Filter by post status, or None for all | "publish" \| "private" \| "draft" \| "pending" \| "future" \| "auto-draft" | No |
| number | Number of posts to retrieve (max 100 per request) | int | No |
| offset | Number of posts to skip (for pagination) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| site | The site ID or domain (pass-through for chaining with other blocks) | str |
| found | Total number of posts found | int |
| posts | List of post objects with their details | List[Post] |
| post | Individual post object (yielded for each post) | Post |

### Possible use case
<!-- MANUAL: use_case -->
**Reviewing Drafts**: List the site's drafts so a workflow can summarize what is waiting to be published.

**Content Audit**: Go through published posts to find ones that need updating or new links.

**Cross-Posting**: Read the latest posts and share each one to another channel.
<!-- END MANUAL -->

---
