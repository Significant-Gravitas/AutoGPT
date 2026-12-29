# Search

## 🔍 Search API Keys Configuration

{% hint style="info" %}
This section is optional. Without an API key, AutoGPT searches the web through DDGS,
which uses DuckDuckGo and other search engines. To use a search API, set its key in your
environment variables or pass it with configuration to the [`WebSearchComponent`](../../forge/component-agent-introduction/built-in-components.md#websearchcomponent).
{% endhint %}

The `web_search` command uses the first of these providers that is set up:

1. [Tavily](https://www.tavily.com/): set `TAVILY_API_KEY` in your `.env` file.
    With a Tavily key, the agent also gets the `search_and_extract` command, which returns the full content of the pages it finds.
1. [Serper](https://serper.dev): set `SERPER_API_KEY` in your `.env` file.
1. DDGS, which needs no API key.
