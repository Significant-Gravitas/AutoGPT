---
description: Connect Gmail, Google Calendar, Slack, Notion and your other apps to AutoGPT. Add any MCP server, give your Experts and workflow blocks the accounts they need, and ask for an app AutoGPT doesn't have yet.
layout:
  description:
    visible: false
---

# Connect Your Apps

Connect an app, and Otto, your Experts and your workflows can work in it for you: read and send email, add events to your calendar, update a spreadsheet or post in Slack. You can connect an app by asking in a chat, from **Settings → Integrations**, or from a block in the builder. Every connection is listed in **Settings → Integrations**, where you can remove the ones you added.

## Google and Microsoft sign-in

If you sign in with **Continue with Google**, Google's consent screen also asks for access to three apps:

- **Gmail**, so Otto can read, send, label and trash your email.
- **Google Drive**, so Otto can open and edit the Docs, Sheets and files you pick, and the ones it creates.
- **Google Calendar**, so Otto can see, add and change your events.

Approve them, and they're connected from the start. **Continue with Microsoft** does the same for your Outlook mail and calendar, and asks for your OneDrive files.

To add Gmail, Drive or Calendar later, ask Otto for something that needs it, such as "What's on my calendar today?", and approve access on the card that appears.

## Connect an app from a chat

Ask Otto in a chat:

> Connect my Notion.

Otto shows a sign-in card. Click its connect button, sign in on the app's own page and approve access.

When a task needs an app you haven't connected, Otto shows the same kind of card first, and carries on once the app is connected.

To choose an app yourself, click **+** in the chat box on **Home** and choose **Connect service**. The **Connect a service** dialog shows **Popular** apps first; search for any other. An app with its own [MCP server](#connect-an-mcp-server) opens on that, and **More ways to connect** shows the other options, such as an API key.

In an Expert's chat, an app you connect this way also goes to that Expert.

### Apps Otto suggests

The tour of **Home** ends with **Or connect your tools first**, which opens **Connect your tools**. It suggests apps to start with, from your conversation with Otto or from the most popular ones. Pick an app, choose how to connect if it asks, and approve access in the app's window. To take the tour again, choose **Show me around** in your account menu.

## Connect and manage apps in Settings

Open **Settings → Integrations** ([platform.agpt.co/settings/integrations](https://platform.agpt.co/settings/integrations)) and click **Connect Service**. Choose an app, then:

- For an app you sign in to, click its sign-in button and approve access in the window that opens. Connecting Google here doesn't include Gmail, Drive or Calendar: [ask Otto for those](#google-and-microsoft-sign-in).
- For an app that uses an API key, create a key in the app's settings. Fill in **Name**, paste the key into **API key** and click **Save API key**.

Some apps offer both, as tabs such as **OAuth** and **API key**.

The page lists your connections under **Tools your experts and workflows use**, and more apps under **Available integrations**. A connection marked **For chats** uses the app's MCP server: Otto and your Experts can work with it, but the app's own blocks in the builder need a separate connection. **AI subscriptions**, at the top, is for something else: running your chats on your own ChatGPT or Microsoft 365 Copilot subscription.

## Connect an MCP server

An MCP server is an app's own connection for AI assistants. Through it, Otto gets the app's own tools.

### From the list

Many apps in **Connect a service** connect through their MCP server, among them Canva, Atlassian, Miro, monday.com, Calendly and Zapier. If an app has more than one way to connect, choose a tab:

- **Sign in** takes you to the app's sign-in page when you click **Connect**.
- **API token** and **Basic authentication** save a token you create in the app. The dialog says what the app needs.
- **No sign-in** is for servers with public tools. **Check connection** shows how many tools the server offers. Nothing is saved: ask Otto or an Expert to use it, or add it to a workflow.

If the app asks, choose your account's **Server region**. An app marked **Setup required** needs details from your own account, such as your instance's address or a setting switched on in the app. The dialog says what to do and links to the app's **Official documentation**.

For catalog updates, see [Maintaining MCP Integrations](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/docs/engineering/hosted-mcp-catalog.md).

### Any other MCP server

Give Otto the server's address in a chat:

> Connect this MCP server: https://gitmcp.io/Significant-Gravitas/AutoGPT

Otto connects and lists the server's tools. If the server needs an account, Otto shows a card to sign in. Otto asks for your approval before it uses a tool that changes something.

You can also add a server that needs an account in **Connect a service**: search for "Model Context Protocol" and choose **Mcp**. Paste the address into **Server URL** and click **Connect** to sign in. If the server takes a token instead, click **Use an API token instead**, choose how the token is sent under **Authentication type**, paste it and click **Save token**.

### In a workflow

In the builder, add the **MCP Tool** block. Enter the server's address in **Server URL** and click **Discover Tools**. If the server needs you to sign in, its sign-in window opens. If the window doesn't open, click **Sign in & Connect**. Then choose a tool and click **Add Block**.

## Give a block an account

In the builder, a block that works with an app, such as a Gmail or Notion block, asks which account to use. The form for starting a workflow asks the same. Choose an account you've connected, or add one with the button there, such as **Add account** or **Add API key**. A few services take a username and password.

Some services, such as AI models, come set up with AutoGPT and use your credits, so their blocks don't ask for an account.

## Give an Expert an app

Each Expert uses the apps you give it, and any its workflows were already using. On the Expert's page, open the **Integrations** tab: **Use existing** gives it an app you've already connected, and **Add integration** connects a new one. An app you connect from an Expert's chat goes to that Expert as well.

## When AutoGPT doesn't have your app

Ask Otto, for example:

> I use Plausible Analytics and don't see it in AutoGPT. Can you connect to it?

Otto looks for a way in and offers what fits:

- **The app's own MCP server.** Plausible has one, so Otto shows a card to sign in.
- **The app's own API.** Many apps let you create an API key. Otto shows a card in the chat to paste it into, and uses the key only for requests to that app.
- **A similar app** that AutoGPT already connects.
- **A feature request.** Say "Ask the AutoGPT team to add this app." Otto files it with the team, or adds yours to an existing request.

Zapier and Composio are both in **Connect a service** as MCP servers, and each works with many more apps. If your app works with one of them, connect it in your Zapier or Composio account, and connect that account to AutoGPT. Otto can then use your app through it.

You can also ask for an app with the **Request an integration** form at [agpt.co/integrations](https://agpt.co/integrations/#request). Requests go to the team that builds AutoGPT's integrations.

## Remove a connection

In **Settings → Integrations**, click the trash icon next to a connection, or tick several and click **Delete selected**, then confirm. Experts and workflows that use it lose access straight away. If the trigger of one of your workflows still uses it, AutoGPT asks once more, because **Force remove** also stops that trigger.

## Self-Hosted Credentials

When self-hosting, configure deployment-level provider keys and OAuth application credentials as environment variables. For the [Docker Hub image](single-container.md), put them in the environment file you pass to `docker run --env-file`; for a Docker Compose or source install, put them in `autogpt_platform/backend/.env`. Register `<your AutoGPT URL>/auth/integrations/oauth_callback` (for example `http://localhost:3000/auth/integrations/oauth_callback`) as each OAuth app's redirect URI, then connect end-user accounts from **Settings → Integrations** as needed. The apps for Slack's and HubSpot's MCP servers use `/auth/integrations/mcp_callback` instead. MCP servers that accept client metadata documents need no app at all: your AutoGPT names itself to them by `<your AutoGPT URL>/oauth/client-metadata.json`. The backend builds that address from `FRONTEND_BASE_URL`, so this works only when `FRONTEND_BASE_URL` is your AutoGPT's public HTTPS address, such as `https://autogpt.example.com`. A trailing slash or `:443` is fine; another spelling, such as an uppercase host or a path, turns this off, and the backend logs a warning saying so. See the [Self-Hosting Guide](getting-started.md) for details.
