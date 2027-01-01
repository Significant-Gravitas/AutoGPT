---
description: Start an AutoGPT workflow from Zapier, Make or n8n by sending its webhook URL a JSON request, send the result back the same way, or import a workflow you built there.
layout:
  description:
    visible: false
---

# Start Workflows from Zapier, Make or n8n

Zapier, Make and n8n can start any AutoGPT workflow that begins with a webhook trigger. Each tool has a step that sends a web request. Point that step at the workflow's webhook URL and send your data as JSON. Every request starts one run of the workflow, with your data as its input.

To move a workflow you've already built in one of these tools into AutoGPT, [import it](#import-a-workflow-instead).

## 1. Get a workflow with a webhook URL

The workflow starts with a **Generic Webhook Trigger** block. The block's **Payload** output holds the JSON that each request sends, and the rest of the workflow reads from it.

**Ask Otto.** Describe the workflow and ask for the trigger in the same message. For example: "Build a workflow that starts from a webhook. Each request sends a sales lead as JSON with a name and a company. The workflow writes a one-sentence summary of the lead and returns it as its output. Then set up the webhook trigger and give me the URL so I can paste it into Zapier." Otto builds the workflow, sets up its trigger and shows the webhook URL, with a button to copy it.

**Or set it up yourself:**

1. In the [Agent Builder](agent-builder-guide.md), add the **Generic Webhook Trigger** block, connect its **Payload** output to the next block, and save.
2. In your Library, open the workflow and click **Setup your task** (**New workflow task** if the workflow already has activity). Fill in anything it asks for, and click **Set up Trigger**. The trigger's panel shows the **Webhook URL** with a copy button.

The URL looks like `https://backend.agpt.co/api/integrations/generic_webhook/webhooks/<id>/ingress`. Anyone who has it can start the workflow, so keep it private, or add a secret token (see below). A workflow that starts from a webhook runs when a request arrives; you can't start it by hand.

## 2. Send a request from your tool

Each tool sends a POST request with a JSON body to the webhook URL. Name the fields however you like. The workflow receives the whole JSON object as its payload, for example `{"name": "Ada Lovelace", "company": "Analytical Engines Ltd"}`.

### Zapier

1. Add an action step with **Webhooks by Zapier** and choose the **POST** event.
2. Set **Payload Type** to **JSON**.
3. Paste the webhook URL into **URL**.
4. Under **Data**, add one row per field, mapping values from earlier steps.
5. Test the step.

Webhooks by Zapier is available on Zapier's paid plans.

### Make

1. Add the **HTTP** app's **Make a request** module.
2. Paste the webhook URL into **URL** and set **Method** to **POST**.
3. Set **Body content type** to **application/JSON**. Then choose a **Body input method**: **Data structure** to map each field, or **JSON string** to write the object yourself.
4. Run the module once to test it.

### n8n

1. Add an **HTTP Request** node. Set **Method** to **POST** and paste the webhook URL into **URL**.
2. Turn on **Send Body** and set **Body Content Type** to **JSON**.
3. Add your fields under **Body Parameters**, or choose **Using JSON** and write the object.
4. Execute the node to test it.

The webhook answers a successful request with status 200, and the run appears under the workflow in your Library. Send the body as JSON: AutoGPT answers a form-encoded body with status 400 and doesn't start a run.

## Protect the webhook with a secret token

The Generic Webhook Trigger has an optional **Secret token** setting. Set it when you set up the trigger in the Library. AutoGPT then accepts only requests that carry the same value in an `X-Webhook-Secret` header, and answers any other request with status 403.

- **Zapier:** under **Headers**, add `X-Webhook-Secret` with your token.
- **Make:** under **Headers**, add a header named `X-Webhook-Secret` with your token.
- **n8n:** turn on **Send Headers** and add `X-Webhook-Secret` with your token under **Header Parameters**.

## Send the result back

To use the workflow's result in your tool, give the tool a webhook of its own and have the workflow send the result there:

- **Zapier:** start a Zap with **Webhooks by Zapier** and the **Catch Hook** event.
- **Make:** start a scenario with the **Webhooks** app's **Custom webhook** trigger.
- **n8n:** start a workflow with a **Webhook** node.

Then add a **Send Web Request** block at the end of your AutoGPT workflow that POSTs the result to that URL, or ask Otto to add it.

To start workflows from your own code instead, use the [AutoGPT Platform API](integrating/api-guide.md).

## Import a workflow instead

To run the whole workflow in AutoGPT, import it, and Otto rebuilds it for you:

1. Export the workflow from your tool as a JSON file:
   - **Zapier:** in the editor, click the Zap's name at the top and export its JSON file. Zapier offers this on its Team and Enterprise plans.
   - **Make:** in the Scenario Builder, click the three dots and choose **Export blueprint**.
   - **n8n:** in the editor, open the **Workflow** menu and choose **Export JSON**.
2. If you typed a password or key into one of its steps, remove it from the file.
3. Open your [Library](https://platform.agpt.co/library), click **Import** and choose **Another platform**.
4. Choose the file and click **Import to Otto**. For a template on n8n.io, paste its link under **Workflow URL** and click **Import from URL** instead.

A chat opens, where Otto rebuilds the workflow, tells you what's different and saves it in your Library. Your logins don't come with the file, so connect the accounts the workflow needs.
