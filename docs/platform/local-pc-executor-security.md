---
description: The security boundaries of AutoGPT's experimental Local PC executor, from OAuth pairing and folder grants to file checks, and why it is not a sandbox.
layout:
  description:
    visible: false
---

# Local PC executor security boundaries

Local PC execution is an experimental, explicitly selected execution target for
a chat. Cloud remains the default. The companion runs on the selected computer
and opens an outbound connection to the AutoGPT deployment. A phone or browser
can browse that computer's folders after pairing; no native folder dialog or
inbound port is required.

## Applying the Muse approach

[Meta's Muse security design](https://research.meta.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse)
treats the model as potentially compromised. Its independent permission
authority, isolated runtime, credential broker, and controlled network egress
limit what a bad tool request can accomplish. These are separate protections:
instructions to the model cannot substitute for any of them.

For this executor, the immediately applicable rule is that a model request
cannot grant itself another machine, folder, or capability. Authorization lives
in the authenticated platform routes and the companion's local configuration.
The companion remains the final authority for whether a locally disabled
operation can execute.

## Current boundaries

| Boundary | Enforcement |
| --- | --- |
| Pairing | Public-client OAuth with PKCE, for the dedicated `CONNECT_LOCAL_EXECUTOR` scope: it grants the Local PC connection and nothing else, and API keys cannot carry it. The platform verifies user, client, and session ownership. Companion keychain records bind deployment, client, and credential-bearing endpoints. Legacy unscoped tokens require reauthentication; redirects cannot forward credentials. |
| Remote folder selection | One-level directory browsing returns expiring, connection-bound opaque references. A raw path supplied by a model is not a selection grant. |
| Chat binding | A selected root grant binds machine, session, revision, canonical folder, and filesystem fingerprint. Reconnection cannot select a different execution target. |
| Organization | Whoever may change a team organization's settings decides whether its members may use their own computers there, and whether Otto may see and control their screens, recording included. The chat's organization decides, whatever a request names. A new chat goes by the one that is open, and a chat with an expert by the one that expert was hired in, checked again as the chat is made. Nothing is cached: files and commands stop at the chat's next message, the screen at the next call. A setting that can't be read refuses, and never falls back to the cloud. The companion's own connection stays its person's. |
| Files | Each file operation validates its complete canonical path, including missing destinations. Content operations check opened descriptors and reject non-regular or multi-linked files before reading/truncating. Moves never fall back to copying across filesystems. |
| Optional capabilities | Shell, computer use, clipboard, and hardware require companion configuration. Platform flags or model output cannot enable them remotely. Local models and recording remain disabled previews. |
| Command approvals | Where approvals are on for an account, each command is checked before it runs. The check is shown the scripts it runs, where they are in the chat's folders. A newer check, which takes the place of the first one account by account, is also told that the command runs on the person's own computer, and is shown the files in these folders that changed since the chat began. So the companion app sends these files to the platform, and that sends them to the models that check the command, but for what it takes out first. Of a settings file such as `.env` or `.env.production`, a model gets no values, except for those that can decide what runs, such as `PATH`, and paths that lead out of the chat's folders. Keys and passwords of the usual kinds are left out of any other file. Of any other file whose name says that it holds a key, such as `server.pem`, and of one that has a private key in it, a model gets nothing but the name. A private key that is a quoted value in a settings file is left out like that file's other values. To find the files that changed, the platform asks the companion app to list folders of the chat; nothing is run for this. Where a card then asks the person, a model also says on it in plain words what the command does. Where approvals aren't on, none of this is read. A standing approval of commands counts on one computer, in the organization it was given in. It never covers commands in the cloud, nor does one of those cover the computer. Reading and writing files in the chosen folders needs no approval. |
| Computer use | The user decides in the authenticated UI. Where approvals are on, the chat's approval card asks: a yes counts on one computer, in the organization it was given in, for the rest of that chat or for as long as the rule the user picks. The clipboard, and each call that reaches the disk, ask on cards of their own. A chat the user set to Unsupervised asks about none of them, as about nothing else: there the switches on the computer are the limit. Elsewhere a consent dialog asks, its decision is scoped to the user, session, machine, and advertised capabilities, and calls that reach the disk are refused. An answer to the dialog, a yes or a no, counts only while it is the dialog that asks: once approvals are on, the card asks anew. Tool registration and invocation check the relevant capability. |
| Transport | Credential-bearing platform connections require HTTPS/WSS; plain HTTP/WS is reserved for explicit loopback development. |
| Cleanup | Deletion removes the persisted chat before best-effort connection cleanup. Cleanup does not create a new executor connection. |

Folder browsing discloses directory names and paths to the paired deployment.
Subsequent file contents, tool results, screenshots, and chat context can also
pass through that deployment and the selected model provider. Running inference
on a local model does not make this relay end-to-end private.

## What is not isolated

The companion is a process running as the operating-system user. It is not a VM
or an OS sandbox. In particular:

- Enabling shell grants commands that user's ordinary file, credential, and
  network access. The selected folder is a working directory for commands, not
  a shell security boundary.
- Desktop input can act in applications outside the selected folder, and
  screenshots can include unrelated information on the screen.
- Descriptor checks reject existing hard-link aliases and unsafe content file
  types, but do not provide complete protection against another local process
  replacing directory ancestors, changing mounts, or adding links during use.
  Do not treat it as isolation from an attacker already
  running as the same user, or use a workspace another untrusted local process
  can rewrite.
- There is no independent credential broker, enforced network egress policy,
  taint tracking, or protection from a compromised platform account.
- Audit records aid investigation; they are not an external authorization
  system. A same-user attacker can access the companion and its state.

Use a dedicated OS account or disposable VM for untrusted projects or commands.
Keep shell and desktop control disabled when file access is sufficient.
Workflow recording remains disabled in the companion until its complete
capture, consent, interpretation, and review path is ready. Local-model routing
also remains disabled: policy/proxy scaffolding is not connected to the chat
service, and platform-to-producer cancellation is not integrated. Its dormant
handler has request/output limits and idle/total deadlines; those are not proof
that a remote inference server has terminated internal work.

## Required security regression checks

Before expanding access, verify these cases at the tool boundary:

1. A Cloud chat rejects a local child connection. A Local PC chat rejects a
   different machine or folder in its handshake.
2. Expired browsing references, a changed connection, and mismatched pagination
   responses cannot select a folder. The UI clears invalid selection state.
3. File writes and moves reject outside-root destinations reached through a
   dangling symlink or traversal through nonexistent parents.
   Reads/writes reject existing hard links without accessing or truncating
   their shared contents; failed cross-device moves preserve the destination.
4. A yes to computer use does not authorize the clipboard, or a call that
   reaches the disk. A no in the consent dialog blocks subsequent calls; after
   a no on a card, the next call asks again.
5. An insecure remote transport is rejected before credentials are sent.
   Changed deployment/client/endpoints cannot reuse another scope's tokens;
   legacy records and redirects cannot forward credentials implicitly.
6. Failed session creation is compensated; a cleanup error after successful
   creation preserves the valid chat. Failed deletion does not detach it.
7. An organization that turns members' computers off refuses a chat already on
   one from its next message, whichever organization the request names. One that
   turns screens off refuses the next call and recording. A setting that can't
   be read refuses too, in words of its own.

These deterministic tests remain necessary even if a model resists prompt
injection in evaluations. Full Muse-style isolation would require a separate
runtime and credential/egress broker on each supported OS. That is future
architecture work, not a guarantee of this preview.
