---
description: Open your first pull request to AutoGPT, from forking the repository and setting it up locally to the pull request template, the CLA, the checks and getting a review.
layout:
  description:
    visible: false
---

# Your first pull request

## Before you start

- Search the [open issues](https://github.com/Significant-Gravitas/AutoGPT/issues) and [pull requests](https://github.com/Significant-Gravitas/AutoGPT/pulls) to check that nobody is already working on the same thing.
- For a bigger change, describe your idea in #dev on [Discord](https://discord.gg/autogpt) before you build it, and open your pull request as a draft early.

## Get the code

1. Fork the [AutoGPT repository](https://github.com/Significant-Gravitas/AutoGPT) on GitHub.
2. Clone your fork, replacing `YOUR-USERNAME` with your GitHub username, and add the main repository as `upstream`:

    ```shell
    git clone https://github.com/YOUR-USERNAME/AutoGPT.git
    cd AutoGPT
    git remote add upstream https://github.com/Significant-Gravitas/AutoGPT.git
    ```

3. Create a branch from `dev`, with a name that says what it's for. Every pull request goes to `dev`; `master` is the release branch.

    ```shell
    git fetch upstream dev
    git checkout -b fix/empty-block-input upstream/dev
    ```

## Set up AutoGPT locally

1. Follow [Manual Setup](https://agpt.co/docs/platform/self-hosting/getting-started#manual-setup) to build and run the platform from your clone. Skip its clone step: you're already in `AutoGPT`, so run `cd autogpt_platform` where it says `cd AutoGPT/autogpt_platform`.
2. Before you run the backend or frontend outside Docker, stop the containers Manual Setup started, from `autogpt_platform`. They hold the ports the local processes need.

    ```shell
    docker compose stop -t 60
    ```

    Use `stop`, not `down`: `down` deletes the containers, and with them RabbitMQ's queues and Redis's data.
3. Follow [Development](https://agpt.co/docs/platform/self-hosting/getting-started#development) to run the backend or frontend outside Docker while you work on it. It starts the database and queues you still need.

## Make your change

- Follow the conventions in [AGENTS.md](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/AGENTS.md), and in the `AGENTS.md` of the part you're changing: the [backend](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/autogpt_platform/backend/AGENTS.md) or the [frontend](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/autogpt_platform/frontend/AGENTS.md).
- Keep the pull request to one purpose. Put an unrelated fix in a pull request of its own.
- Before you ask for a review, work through the [Development checklist](development-checklist.md).

## Open the pull request

1. Push your branch to your fork:

    ```shell
    git push -u origin fix/empty-block-input
    ```

2. Open a pull request from your branch on GitHub. GitHub suggests `master` as the base branch: change it to `dev`.
3. Give it a [Conventional Commits](https://www.conventionalcommits.org/) title with a scope, such as `fix(backend): handle empty block input`. The type is one of `feat`, `fix`, `refactor`, `ci`, `docs` or `dx`, and the scope names the part you changed, such as `platform`, `backend`, `frontend`, `blocks` or `infra`. When your pull request merges, its title becomes the commit title on `dev`.
4. Fill in the [pull request template](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/.github/PULL_REQUEST_TEMPLATE.md): why you made the change, what it changes and how, which AI tools you used, and the checklist with your test plan.

## Sign the CLA

Contributions to the `autogpt_platform` folder are made under our [Contributor License Agreement](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/autogpt_platform/Contributor%20License%20Agreement%20%28CLA%29.md) (CLA). Contributions to the rest of the repository are made under the MIT license.

If your pull request changes `autogpt_platform` and you haven't signed the CLA yet, the CLA assistant comments on it with a link. Sign with your GitHub account. You sign once, and it covers your later pull requests too.

- Every commit author has to sign, and each commit's email address must be on its author's GitHub account.
- If the CLA is still unsigned 30 days after you opened the pull request, the pull request is closed.

## Checks and review bots

- **Checks:** GitHub Actions runs the linters, type checks and tests for the parts you changed. If one fails, open its **Details**, fix the cause and push again. `Check PR Status` passes once every other check has, and a pull request can't merge without it.
- **Review bots:** [CodeRabbit](https://coderabbit.link/autogpt) reviews your pull request within a few minutes, and other AI review bots may comment too. CodeRabbit doesn't review a draft until you mark it **Ready for review**; for an earlier review, tick **Trigger a manual review** in its comment. A maintainer may also ask our own review bot, `autogpt-pr-reviewer`, for a review. Fix what a bot finds, or reply to say why not. Thanks to CodeRabbit for reviewing our pull requests.
- **Conflicts:** if your branch conflicts with `dev`, a bot labels the pull request `conflicts` and says so in a comment. Fetch `upstream/dev`, merge it into your branch, resolve the conflicts and push.

## Get it reviewed

To get your pull request reviewed, join the [AutoGPT Discord](https://discord.gg/autogpt) and mention `@Maintainer` in #dev with a link to it. If you opened it as a draft, mark it **Ready for review** first.

Reply to each review comment, and push your fixes to the same branch. Every review thread has to be resolved before the pull request can merge. A maintainer merges it once it's approved and every check passes.

## Using AI tools

You can use AI tools to work on your change. If you do:

- List each tool and its model in the template's **Agents and large language models used** section, such as `Claude Code with Claude Opus 4.1`. Write `None` if you used none.
- You're responsible for the change: you understand it, you've tested it, and you answer review comments yourself.
