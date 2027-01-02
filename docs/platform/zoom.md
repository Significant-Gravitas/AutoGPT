---
description: Connect Zoom to AutoGPT so Otto can schedule your meetings and find what was said in them. How to add the Zoom app, use it and remove it.
layout:
  description:
    visible: false
---

# Connect Zoom

Connect Zoom, and Otto and your Experts can work with your meetings for you. They can schedule, change or cancel a meeting, find a past meeting and read its summary, transcript, recordings and notes, search your Zoom workspace, read or create Zoom Docs and Hub files, and share a doc with the people you name.

## What you need

- A paid Zoom Workplace plan (Pro or higher). Zoom's tools for AI assistants need one.
- Meeting summaries or Smart Recording turned on for the meetings you want Otto to find.
- A ZoomMate license if you want Otto to ask questions across your Zoom workspace. Searching doesn't need one.

## Add the Zoom app

**From a chat:** ask Otto:

> Connect my Zoom.

Otto shows a sign-in card. Click its connect button, sign in to Zoom and click **Allow**.

**From Settings:** open **Settings → Integrations** ([platform.agpt.co/settings/integrations](https://platform.agpt.co/settings/integrations)) and click **Connect Service**. Choose **Zoom** and click **Connect**. Then sign in to Zoom and click **Allow**.

Zoom's page lists what AutoGPT asks to do:

- manage your meetings, and start or stop recording in a meeting that is under way
- read your recordings and notes
- search your Zoom workspace
- read and create Docs and Hub files, and change who a doc is shared with
- read your Zoom Workflows and add new ones

The connection acts as you, so it can only see and change what your Zoom user can.

## Use Zoom with Otto

Ask in a chat, for example:

> What meetings did I have this week?

> Summarize yesterday's call with Acme and draft a follow-up email.

> Schedule a 30-minute Zoom meeting with the design team on Tuesday at 10am.

> Find the recording of last Thursday's team meeting.

To let an Expert use Zoom, open the Expert's page, go to the **Integrations** tab and choose **Use existing**.

## Remove the Zoom app

**In AutoGPT:** open **Settings → Integrations**, click the trash icon next to your Zoom connection and confirm. AutoGPT deletes the Zoom sign-in it stored, and Otto, your Experts and your workflows lose access straight away.

**In Zoom:** sign in to the [Zoom App Marketplace](https://marketplace.zoom.us/), open **Manage → Added Apps**, find **AutoGPT** and click **Remove**. Zoom then ends AutoGPT's access.

Your chats keep any meeting details Otto already used in them. To remove those, delete the chat.

Otto and your Experts may also have saved details from a meeting to their memory, and deleting a chat doesn't remove those. Ask whoever saved them to forget them, for example:

> Forget what you saved about yesterday's call with Acme.
