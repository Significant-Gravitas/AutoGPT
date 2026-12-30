# Introduction

## AutoGPT Agent

[🔧 **Setup**](../setup/autogpt-classic-agent-setup.md)
&ensp;|&ensp;
[💻 **User guide**](../setup/usage.md)
&ensp;|&ensp;
[🐙 **GitHub**](https://github.com/Significant-Gravitas/AutoGPT/tree/master/classic/original_autogpt)

**Location:** `classic/original_autogpt/` in the GitHub repo

**Maintenance Notice:** AutoGPT Classic is not supported from a security perspective.
Dependencies will not be updated, nor will issues be fixed. If someone wishes to
contribute to novel development, we will give best effort merging to the changes that
pass the existing CI.

AutoGPT Classic was conceived when OpenAI published their GPT-4 model accompanied by a paper
outlining the advanced reasoning and task-solving abilities of the model. The concept
was (and still is) fairly simple: let an LLM decide what to do over and over, while
feeding the results of its actions back into the prompt. This allows the program to
iteratively and incrementally work towards its objective.

The fact that this program is able to execute actions on behalf of its user makes
it an **agent**. In the case of AutoGPT Classic, the user has to authorize every action
that the agent's permission settings don't already allow.

AutoGPT Classic is a **generalist agent**, meaning it is not designed with a specific task in
mind. Instead, it is designed to be able to execute a wide range of tasks across many
disciplines, as long as it can be done on a computer.

## AutoGPT Classic Documentation

Welcome to the AutoGPT Classic Documentation.

The AutoGPT Classic project consists of three main components:

- The [Agent](#agent) &ndash; also known as just "AutoGPT Classic"
- The [Benchmark](#benchmark) &ndash; AKA `direct_benchmark`
- The [Forge](#forge)

To tie these together, they share one [uv](https://docs.astral.sh/uv/) project in the `classic` folder, which provides the [commands](#cli) to run them.

### 🤖 Agent

**[📖 About AutoGPT Classic](#autogpt-agent)**
&ensp;|&ensp;
**[🔧 Setup](../setup/autogpt-classic-agent-setup.md)**
&ensp;|&ensp;
**[💻 Usage](../setup/usage.md)**

The former heart of AutoGPT, and the project that kicked it all off: a semi-autonomous agent powered by LLMs to execute any task for you\*.

We continue to develop this project with the goal of providing access to AI assistance to the masses, and building the future transparently and together.

- 💡 **Explore** - See what AI can do and be inspired by a glimpse of the future.

- 🚀 **Build with us** - We welcome any input, whether it's code or ideas for new features or improvements! Join us on [Discord](https://discord.com/invite/autogpt) and find out how you can join in on the action.

If you'd like to see what's next, check out the [AutoGPT Platform](https://agpt.co/docs/platform).

\* it isn't quite there yet, but that is the ultimate goal that we are still pursuing

---

### 🎯 Benchmark

**[🗒️ Readme](https://github.com/Significant-Gravitas/AutoGPT/blob/master/classic/direct_benchmark/README.md)**

Measure your agent's performance! `direct_benchmark` runs the AutoGPT Classic agent directly, without the Agent Protocol server, so it can run several prompt strategies and models side by side. The benchmark offers a stringent testing environment. Our framework allows for autonomous, objective performance evaluations, ensuring your agents are primed for real-world action.

<!-- TODO: insert visual demonstrating the benchmark -->

---

### 🏗️ Forge

**[📖 Introduction](../forge/get-started.md)**
&ensp;|&ensp;
**[🚀 Quickstart](https://github.com/Significant-Gravitas/AutoGPT/blob/master/classic/forge/README.md#quick-start)**

<!-- TODO: have the guides all in one place -->

Forge your own agent! The Forge is a ready-to-go template for your agent application. All the boilerplate code is already handled, letting you channel all your creativity into the things that set *your* agent apart.

- 🛠️ **Building with Ease** - We've set the groundwork so you can focus on your agent's personality and capabilities. Comprehensive tutorials are available [here](https://aiedge.medium.com/autogpt-forge-e3de53cc58ec).

---

### 🔧 CLI

All the components of AutoGPT Classic are in one [uv](https://docs.astral.sh/uv/) project, in the `classic` folder of the repo. [Install uv](https://docs.astral.sh/uv/getting-started/installation/), and you're ready to go. The commands below install what they need the first time that you use them!

Common commands, run in the `classic` folder:

* `uv run autogpt` &ndash; [runs](../setup/usage.md#run-cli-mode) the AutoGPT Classic agent in your terminal
* `uv run autogpt acp` &ndash; runs the AutoGPT Classic agent [in your code editor](../setup/usage.md#acp-in-your-code-editor). The editor starts this itself
* `uv run python -m forge` &ndash; runs the Forge agent
* `uv run direct-benchmark run` &ndash; benchmarks the AutoGPT Classic agent

---

🤔 Join the AutoGPT Discord server for any queries:
[discord.gg/autogpt](https://discord.com/invite/autogpt)

#### Glossary of Terms

- **Repository**: Space where your project resides.
- **Forking**: Copying a repository under your account.
- **Cloning**: Making a local copy of a repository.
- **Agent**: The AutoGPT you'll create and develop.
- **Benchmarking**: Testing your agent's skills in the Forge.
- **Forge**: The template for building your AutoGPT agent.
