---
description: The AutoGPT Platform runs continuous AI agents you build from blocks; see its architecture, supported LLM providers, licenses and ways to get started.
layout:
  description:
    visible: false
---

# What is the AutoGPT Platform?

The AutoGPT Platform is a groundbreaking system that revolutionizes AI utilization for businesses and individuals. It enables the creation, deployment, and management of continuous agents that work tirelessly on your behalf, bringing unprecedented efficiency and innovation to your workflows.

{% hint style="success" %}
**See it in action:** [**Start free for 7 days**](https://platform.agpt.co/signup?utm_source=docs&utm_medium=platform_overview) with nothing to install, or [**take the interactive tour**](https://platform.agpt.co/tour/chat?utm_source=docs&utm_medium=platform_overview) to watch AutoPilot build and run an agent in your browser.
{% endhint %}

## Key Features

* **Seamless Integration and Low-Code Workflows**: Rapidly create complex workflows without extensive coding knowledge.
* **Autonomous Operation and Continuous Agents**: Deploy cloud-based assistants that run indefinitely, activating on relevant triggers.
* **Intelligent Automation and Maximum Efficiency**: Streamline workflows by automating repetitive processes.
* **Reliable Performance and Predictable Execution**: Enjoy consistent and dependable long-running processes.

## Platform Architecture

The AutoGPT Platform consists of two main components:

### 1. AutoGPT Server

The powerhouse of our platform, containing:

* **Source Code**: Core logic driving agents and automation processes.
* **Infrastructure**: Robust systems ensuring reliable and scalable performance.
* **Marketplace**: A comprehensive marketplace for pre-built agents.

### 2. AutoGPT Frontend

The user interface where you interact with the platform:

* **Agent Builder**: Design and configure your own AI agents.
* **Workflow Management**: Build, modify, and optimize automation workflows.
* **Deployment Controls**: Manage the lifecycle of your agents.
* **Ready-to-Use Agents**: Select from pre-configured agents.
* **Agent Interaction**: Run and interact with agents through a user-friendly interface.
* **Monitoring and Analytics**: Track agent performance and gain insights.

## Platform Components

### Agents and Workflows

In the platform, you can create highly customized workflows to build agents. An agent is essentially an automated workflow that you design to perform specific tasks or processes. Create customized workflows to build agents for various tasks, including:

* Data processing and analysis
* Task scheduling and management
* Communication and notification systems
* Integration between different software tools
* AI-powered decision making and content generation

### Blocks as Integrations

Blocks represent actions and are the building blocks of your workflows, including:

* [Connections to external services](https://agpt.co/integrations/)
* Data processing tools
* AI models for various tasks
* Custom scripts or functions
* Conditional logic and decision-making components

You can learn more under: [Build your own Blocks](new_blocks.md)

## Available Language Models

The full model list — models, capabilities, context windows, and pricing — lives in the model catalog checked into the platform itself (`autogpt_platform/backend/backend/data/llm_registry/catalog.py`), so every install ships with the exact list its code supports. The platform comes pre-integrated with cutting-edge LLM providers:

* OpenAI - <https://openai.com/>
* Anthropic - <https://www.anthropic.com/>
* Groq - <https://groq.com/>
* Llama - <https://www.llama.com/>
* AI/ML API - <https://aimlapi.com/>
  * AI/ML API provides 300+ AI models including Deepseek, Gemini, ChatGPT. The models run at enterprise-grade rate limits and uptimes.

## License Overview

We've adopted a dual-license approach to balance open collaboration with sustainable development:

* **MIT License**: The majority of the AutoGPT repository remains under this license.
* **Polyform Shield License**: Applies to the new `autogpt_platform` folder.
* **Docker image**: The single-container image also bundles third-party services under their own licenses, including FalkorDB under SSPL-1.0. Their license files are in the image under `/usr/share/licenses/`.

This strategy allows us to share previously closed-source components, fostering a vibrant ecosystem of developers and users.

## Ready to Get Started?

* **Just want to try it?** [**Start free for 7 days**](https://platform.agpt.co/signup?utm_source=docs&utm_medium=platform_getstarted) and start building in your browser — no install required. Prefer to watch first? [**Take the interactive tour**](https://platform.agpt.co/tour/chat?utm_source=docs&utm_medium=platform_getstarted).
* **Cloud:** Read the [Getting Started (Cloud)](getting-started-cloud.md) guide to start using the hosted platform immediately, or see [what each hosted plan costs](https://agpt.co/pricing/).
* **Self-Host:** Run the whole platform from one Docker image, `significantgravitas/autogpt` on Docker Hub, with the [single-container guide](single-container.md), or read the [Self-Hosting Guide](getting-started.md) to run each service with Docker Compose on your own infrastructure.
* **Build on it:** Run and build agents from your own code with the [AutoGPT Platform API](integrating/api-guide.md), or give Claude, Cursor or another AI tool access through its [MCP server](integrating/mcp-server.md).
