# Share Your Debug Logs

Do you notice weird behavior with your agent? Do you have an interesting use case? Do you have a bug you want to report?
Follow the steps below to enable your logs and upload them. You can include these logs when making an issue report or discussing an issue with us.

## Enable Debug Logs

Activity, Error, and Debug logs are located in `classic/forge/logs`

To print out debug logs:

```shell
poetry run autogpt run --debug     # on Linux / macOS

.\autogpt.bat run --debug    # on Windows

docker compose run --rm auto-gpt run --debug    # in Docker
```

## Share your logs

Attach the log files from `classic/forge/logs` to your [GitHub issue](https://github.com/Significant-Gravitas/AutoGPT/issues), or share them when you ask for help in the [Discord](https://discord.com/invite/autogpt). Check them for API keys and personal data first.
