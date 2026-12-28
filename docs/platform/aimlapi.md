---
description: Generate text with AI/ML API's Llama 3.3 70B model in a locally running AutoGPT, and reach AI/ML API's hosted MCP server through the MCP Tool block.
layout:
  description:
    visible: false
---

# 🧠 Running AI/ML API with AutoGPT

Follow these steps to connect **AI/ML API** with the **AutoGPT** platform for high-performance AI text generation.

---

## ✅ Prerequisites

1. Make sure you have gone through and completed the [AutoGPT Setup Guide](https://agpt.co/docs/platform/getting-started), and AutoGPT is running locally at `http://localhost:3000`.
2. You have an **API key** from [AI/ML API](https://aimlapi.com/app/keys?utm_source=autogpt&utm_medium=github&utm_campaign=integration).

---

## ⚙️ Setup Steps

### 1. Start AutoGPT Locally

Follow the official guide:
[📖 AutoGPT Getting Started Guide](https://agpt.co/docs/platform/getting-started)

Make sure AutoGPT is running and accessible at:
[http://localhost:3000](http://localhost:3000)

> 💡 Keep AutoGPT running in a terminal or Docker throughout the session.

![Step 1 AutoGPT Running](../content/imgs/aimlapi/Step%201%20AutoGPT%20Running.png)

---

### 2. Open the Visual Builder

Open your browser and go to:
[http://localhost:3000/build](http://localhost:3000/build)

Or click **“Build”** in the navigation bar.

![Step 2 Build Screen](../content/imgs/aimlapi/Step%202%20Build%20Screen.png)

---

### 3. Add an AI Text Generator Block

1. Click the **"Blocks"** button on the left sidebar.

![Step 3 AI Block](../content/imgs/aimlapi/Step%203%20AI%20Block.png)

2. In the search bar, type `AI Text Generator`.
3. Drag the block into the canvas.

![Step 4 AI Generator Block](../content/imgs/aimlapi/Step%204%20AI%20Generator%20Block.png)

---

### 4. Select an AI/ML API Model

Click the AI Text Generator block to configure it.

In the **LLM Model** dropdown, select the model currently available from AI/ML API:

![Step 5 AIMLAPI Models](../content/imgs/aimlapi/Step%205%20AIMLAPI%20Models.png)

| Model | Model ID |
| --- | --- |
| Llama 3.3 70B Instruct Turbo | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |

> ✅ This model is available via the OpenAI-compatible API from [AI/ML API](https://aimlapi.com/app/?utm_source=autogpt&utm_medium=github&utm_campaign=integration)

---

### 5. Configure the Prompt and API Key

Inside the **AI Text Generator** block:

1. Enter your prompt text in the **Prompt** field.
2. Enter your **AI/ML API Key** in the designated field.

🔐 You can get your key from:
[https://aimlapi.com/app/keys/](https://aimlapi.com/app/keys?utm_source=autogpt&utm_medium=github&utm_campaign=integration)

![Key Placeholder](../content/imgs/aimlapi/Step%206.1%20Key%20Placeholder.png)

![Key Empty](../content/imgs/aimlapi/Step%206.2%20No%20Fill%20Key%20Placeholder.png)

![Key Filled](../content/imgs/aimlapi/Step%206.3%20Filled%20Key%20Placeholder.png)

![Overview](../content/imgs/aimlapi/Step%206.4%20Overview.png)

---

### 6. Save Your Agent

Click the **“Save”** button at the top-right of the builder interface:

1. Give your agent a name (e.g., `aimlapi_test_agent`).
2. Click **“Save Agent”** to confirm.

![Save Agent](../content/imgs/aimlapi/Step%207.1%20Save.png)

> 💡 Saving allows reuse, scheduling, and chaining in larger workflows.

---

### 7. Run Your Agent

From the workspace:

1. Press **“Run”** next to your saved agent.
2. The request will be sent to the selected AI/ML API model.

![Run Agent](../content/imgs/aimlapi/Step%208%20Run.png)

---

### 8. View the Output

1. Scroll to the **AI Text Generator** block.
2. Check the **Output** panel below it.
3. You can copy, export, or pass the result to further blocks.

![Agent Output](../content/imgs/aimlapi/Step%209%20Output.png)

---

## 🔄 Expand Your Agent

Now that AI/ML API is connected, expand your workflow by chaining additional blocks:

* 🔧 **Tools** – fetch URLs, call APIs, scrape data
* 🧠 **Memory** – retain context across interactions
* ⚙️ **Actions / Chains** – create full pipelines

---

## 🔌 Use the AI/ML API MCP Server

AI/ML API also runs a hosted MCP server at `https://mcp.aimlapi.com/mcp`. It is listed in the MCP catalog as **AI/ML API**, next to the AI/ML API model credentials, and gives a workflow tools to find and compare models, generate images, video and audio, and call Agent Tools such as web search and page extraction.

1. Add an **MCP Tool** block and enter `https://mcp.aimlapi.com/mcp`.
2. Click **Connect & Discover** and sign in with your AI/ML API account, or paste the same API key you use for the models (from [aimlapi.com/app/keys](https://aimlapi.com/app/keys)).
3. Pick a tool, such as `models_search`, and fill in its arguments.

Anything that runs a model or an Agent Tool is billed to your AI/ML API balance, and so are the `jev_tool_search` and `jev_model_search` searches. Model lookups, account checks and `ping` are free. See the [AI/ML API MCP documentation](https://docs.aimlapi.com/quickstart/mcp) for details.

To run an Agent Tool as a step of its own in a workflow, use the **AI/ML API Tools Search**, **AI/ML API Tools Inspect** and **AI/ML API Tools Run** blocks with your own AI/ML API key. The Run block caps what one run may cost with `max_cost_usd` ($0.25 unless you change it) and reports what it did cost.

In a chat you don't need the block, or to name a tool. Once your AI/ML API account is connected, ask Otto for the result, such as a TikTok profile or recent app store reviews. When nothing built into AutoGPT does the job, Otto finds the right Agent Tool and runs it. Because the tools are billed to your own balance, Otto doesn't suggest AI/ML API until you've connected it; ask for it by name and Otto shows you where to connect. To cap what it can spend, set a spending limit on your key in AI/ML API.

---

🎉 You’re now generating AI responses using enterprise-grade models from **AI/ML API** in **AutoGPT**!
