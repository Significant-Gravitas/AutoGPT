---
description: Schedule an AutoGPT agent to run on set days and times with fixed inputs, or start it from a webhook with a trigger block, and compare the two.
layout:
  description:
    visible: false
---

# Scheduling & Triggers

## Overview

AutoGPT agents can be run on demand, on a recurring schedule, or automatically in response to external events via webhooks. This guide covers both scheduling and trigger-based execution.

## Scheduling an Agent

Scheduling lets you run an agent automatically on a recurring basis with pre-configured inputs.

### Setting Up a Schedule

1. Go to your [Agent Library](agent-library.md) and open the agent you want to schedule
2. Click **New workflow task** (the same button used for manual runs), or **Setup your task** if the workflow has no activity yet
3. Fill in all the input fields with the values you want the agent to use
4. At the bottom of the input form, you'll see two buttons: **Start Task** and **Schedule Task**
5. Click **Schedule Task**

### Configuring the Schedule

The schedule configuration screen allows you to set:

| Setting | Description |
|---------|-------------|
| **Schedule Name** | A descriptive name for this schedule |
| **Repeats** | Frequency — e.g., Weekly |
| **Repeats On** | Select specific days (individual days, weekdays, weekends, or select all) |
| **At** | The time of day to run (hour and minute) |
| **Timezone** | Schedule runs in your local timezone, displayed on screen |

**Example:** Run "Keyword SEO Expert" every weekday at 9:00 AM in the timezone shown in the schedule form.

### Managing Schedules

After creating a schedule, you can view and manage it on your agent's detail page:

- Open the agent from your library
- Select the **Scheduled** tab
- The tab shows the count of active schedules (e.g., `Scheduled 1`)

## Triggers (Webhook-Based Execution)

Triggers allow external services or your own code to start an agent automatically by sending data to a webhook URL.

### How Triggers Work

Unlike standard input blocks, **trigger blocks** are a special type of input block. When you add a trigger block to your agent in the builder, the agent's execution model changes — instead of being started manually, it waits for incoming webhook events.

### Setting Up a Trigger

#### Step 1: Add a Trigger Block in the Builder

1. Open the [Agent Builder](agent-builder-guide.md)
2. From the blocks menu, add a **trigger block** to your agent
3. Connect it to the rest of your workflow like any other input block
4. Save your agent

#### Step 2: Configure the Trigger in Your Library

1. Go to your [Agent Library](agent-library.md) and open the agent
2. Click **New workflow task**, or **Setup your task** if the workflow has no activity yet
3. Enter the trigger name and description and complete any required inputs or credentials
4. Click **Set up Trigger**

#### Step 3: Copy the Webhook URL

Once the trigger is created, you'll see a status panel:

> **Trigger Status**
>
> Status: **Active**
>
> This trigger is ready to be used. Use the Webhook URL below to set up the trigger connection with the service of your choosing.
>
> **Webhook URL:** `https://backend.agpt.co/api/integrations/generic_webhook/webhooks/<webhook-id>/ingress`

Copy this webhook URL and provide it to the external platform or code that will be sending events to trigger your agent.

{% hint style="info" %}
Trigger-based agents cannot be started manually. Configure them through **Setup your task** (or **New workflow task**) and **Set up Trigger**, then send data to the webhook URL to execute them.
{% endhint %}

To start a workflow from Zapier, Make or n8n, see [Start Workflows from Zapier, Make or n8n](zapier-make-n8n.md).

### Example Use Cases

- **GitHub webhook**: Trigger an agent whenever a pull request is opened
- **Payment processor**: Run an agent when a new payment is received
- **Form submission**: Process data when a user submits a form on your website
- **Custom integration**: Send data from any service that supports webhooks

## Schedule vs. Trigger

| | Schedule | Trigger |
|---|----------|---------|
| **How it starts** | Automatically at configured times | When an external event sends data to the webhook URL |
| **Input source** | Pre-configured when the schedule is created | The incoming webhook payload, plus any inputs configured when the trigger was set up |
| **Use case** | Recurring tasks with fixed inputs (daily reports, weekly summaries) | Event-driven tasks (new PR opened, form submitted, payment received) |
| **Setup** | Through the **New workflow task** → **Schedule Task** flow | Through trigger blocks in the builder, then **New workflow task** → **Set up Trigger** in the library |
