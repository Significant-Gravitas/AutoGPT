# AutoGPT mobile app (proof of concept)

An Expo Router app for iOS and Android that talks to the same web app and backend as the site.

## What it does

- **Login:** email and password, Continue with Apple (iOS), Continue with Google and Continue with Microsoft. The app has no sign-up form, though a first Apple, Google or Microsoft sign-in makes an account on the server, which then meets the plan check below.
- **Plan check:** after sign-in and at every launch the app asks the server whether the account has a plan. On a server that sells plans, an account with none sees a screen it can't get past: "Get a subscription" opens the web's sign-up page in the browser, and the app checks again when you come back. Nothing in the app takes payment.
- **Home:** laid out like the ChatGPT app. A pill at the top picks who you are talking to (Otto or one of your experts); the page stays empty, with a short list just above the composer: what needs you and what is running or next, then starters. The composer's main button dictates until there is something to send.
- **Chats:** as in the ChatGPT app, the menu slides in over most of the screen and pushes the page aside, rounded and faded; tap what is left of the page to close it. It has search, your team, the Marketplace and "All chats" (every chat grouped by expert), then one row per expert with their latest chat, with a floating "New chat" pill and your avatar (settings, sign out) at its foot. In a chat you can send, stream, stop, load earlier messages, and pick up a reply that is still running or was dropped. Long-press a chat in "All chats", the drawer or search to rename, pin, unpin or delete it; pinned chats sit at the top.
- **Search:** chips under the drawer's search field narrow it to Chats, Experts, Files or Routines, or show All, with a section for each. Chats match by title or expert; files are searched on the server. Tap an expert to start a chat with them, a file to open it, or a routine to open that expert's latest chat, whose panel lists it.
- **Chat feel:** a sent message moves to the top of the screen and the reply fills in below it at an even pace, without the view chasing it; an arrow brings you back to the end. The thread moves with the keyboard frame by frame, and dragging it down closes the keyboard. Long-press a message to copy or share it, or choose Select Text to see its words on a sheet: select a part, or nothing for the whole message, and "Add to chat" puts it in the composer as a quote, after anything already there. The composer is the same card as on Home.
- **Drafts:** text left in a chat's composer is still there when you come back to that chat, even after the app restarts. Sending clears it, and signing out clears every draft. The phone keeps drafts for your 50 most recently edited chats; an older one is gone after the app restarts.
- **Opening fast:** the app saves the chat list, your experts and your last few chats on the phone, so they open at once and then catch up with the server. A chat also starts loading as your finger lands on its row.
- **Steps:** while the expert is thinking or working, a single pulsing line shows until the reply lands, then the steps fold to one expandable line.
- **Share into the app:** AutoGPT shows in the phone's share sheet for links, text, photos and files (up to ten). Sharing opens AutoGPT on a small sheet: who it goes to (Otto, or one of your experts), an optional note, and Send, which starts a new chat with it. Files upload only when you tap Send. If they can't go, "Open in AutoGPT" puts the message and any files that did upload in Home's composer to finish there. A share made while signed out waits until you sign in.
- **Attach and dictate:** in a chat, attach photos and files; anywhere the composer is, dictate into the field. While you talk the mic button is an orb that moves with your voice; tap it to use what you said.
- **Links, Siri and Shortcuts:** `autogpt-app://prompt?expert=<id>&text=<message>` opens a new chat with that expert, or with Otto when there is no `expert`, with the message in the composer, unsent. `dictate=1` starts listening only when the iPhone's Start Dictation action sent the link; from any other app the composer opens without the microphone. The message is cut to 1,000 characters. A link that comes before sign-in waits until Home opens, and an expert who isn't on your team leaves the message with Otto, with a note saying so. On iPhone, Shortcuts, Siri, Spotlight and the Action Button get three actions: Send Message (pick Otto or an expert, then say or type the message; the app opens with it ready to send), Start Dictation (opens a chat that is already listening, with Otto unless you pick someone) and List Experts (your team, to pass on to Send Message).
- **Home-screen widgets:** on iPhone and Android. The small one is Ask Otto: one tap opens a chat with Otto that is already listening. The medium one adds what needs you and what is running, the same items Home shows above the composer; tap one to open its chat or your team.
- **Connecting services:** when Otto or an expert needs a service, the chat shows a card with one row per service: sign in, add a key or login, reconnect, or allow an expert to use an account you already have. Once every row is connected, the chat carries on by itself after a sign-in from the card; a card whose accounts were already there, or one setting up a trigger, shows Continue instead. For Ayrshare, link your social accounts in the in-app browser, then tap Continue in chat. ChatGPT (Codex) shows a code to enter on ChatGPT's page and marks the row connected after sign-in.
- **Approvals:** when Otto or an expert asks before acting, the chat shows the oldest waiting request just above the composer: what it wants to do and its first inputs, with Approve and Reject (Release and Keep it out for a read held back because it carries instructions). Tap it for the request in a sheet, every input with each list in full, though the server may shorten a very long input. For a command or other code the server can send an automatic summary in plain words: what it does and what can't be undone. The app says that it can be wrong, and keeps the code one tap away in the sheet; without a summary the code stays in view. When the server offers it, the sheet can also stop asking for that action, in this chat, in every chat with that expert, or across your team; a read held back or a request to spend never offers this. An answer leaves a short receipt and the chat carries on by itself once nothing else waits, unless the chat still has a question open for you, when it waits for that answer; with others still waiting, Continue now carries on with what you answered. A request answered on the web or on Home shows "Answered elsewhere".
- **Images and visual answers:** images in a reply show inline, and a tap opens one full screen. Files from your workspace load at once with your sign-in; an image from another site shows its address first and loads when you tap it. When Otto answers with cards, as on the web, the chat draws them natively: headline numbers, charts, workflow steps, images, timelines, tables and options to tap, which send the option as your reply.
- **Routine notices:** when a routine is skipped or fails, its chat shows a note with its buttons: resume it, run it less often, reconnect a service, or open the page it links to (the plan screen in the app, anything else on the web).
- **Chat panel:** tap the name at the top of a chat; the panel slides in from the right over the whole screen; the back arrow, a swipe right or Android's back button closes it. The chat's header floats over the thread, which fades out under it. It shows who the chat is with, then three tabs. For an expert: Activity (routines, upcoming runs, recent runs, their computer and, while its screen is on, Watch), Library (files) and Connections. For Otto: Activity (Otto's routines), Library (the chat's files) and Connections (your accounts). In an expert's panel, the bell at the top turns off notifications when they finish or wait for you, on the phone and in the browser. Share the chat from its top bar.
- **Routines:** the chat panel's Activity tab lists the expert's routines, or Otto's in a chat with Otto, each with an on/off switch; swipe one left to delete it. Tap one for what it does, when it runs and its recent runs, each marked Running, Succeeded or Failed with the reason; tap a run to open the chat it ran in, and Resume one a failure streak paused. "Add", beside the Routines title, puts "Set up a routine to " in the chat's composer, and "Edit routine" puts the routine as it stands there, to finish in your own words. A routine with questions still to answer is switched on the same way, in chat.
- **Watching a computer:** Watch, on the expert panel's Computer row or on the card a chat shows when Otto or an expert turns a screen on, opens that computer's live screen full screen. It starts view only; "Take control" passes your taps to the computer, with a Keyboard button for typing a password or a code, and "I'm done" hands it back to view only. A link that has run out, or a computer that has stopped, shows "This screen is no longer live." The app trades the backend's owner-bound preview link, with its own token, for the screen's address, then opens that address without the token in a private web view that may go nowhere else.
- **Connections:** the chat panel's Connections tab lists the accounts the expert can use (Remove takes away their access, not the account) and what their workflows still need; in a chat with Otto it lists every account you have connected, and you disconnect one in Settings on the web. "Add connection" allows an account you have or connects a new service, an MCP server by address included.
- **Team:** the experts you have hired; tap one to chat. Create a new expert from the header with a name and an area: they start with that area's skills (listed as you pick), work out their job from the name, and say hello in their first chat. Or hire one from the Marketplace. Long-press an expert here, or tap the gear in their chat panel, to manage them: name and instructions, weekly budget, approval mode (when that is turned on for your account), Reset (back to how they were the day you hired or created them) and Fire.
- **Marketplace:** "Hire an expert" shows your team first, with an open seat for each area nobody covers, then the experts grouped by area (uncovered areas first) and a search by job or name; hire with the + on a row or from an expert's page (their area, first skills and all skills), and the new expert says hello in their first chat.
- **Settings:** a native screen reached from your avatar at the bottom of the drawer: your account, your plan (read only), appearance, help and legal links, sign out and delete account. Notifications sets the email briefing, alerts and your time zone (with an offer to use the phone's). Memory shows what Otto knows about your work and its recent memories; forget one, or erase all. "Share usage data" turns usage analytics on or off.
- **Push:** on a phone, a notification when a reply is ready or something waits on your approval; tapping it opens what it is about. While you are using the web app (its tab shown, focused and touched in the last few minutes), a finished reply shows there and not on the phone, and a question or approval reaches the phone only if it still waits three minutes later. Once you send the first message of a new chat, a sheet says what push is for before the phone asks; it shows only once. Settings → Notifications has a Push group: turn push on or off for this phone, and choose whether the lock screen shows what a message says. If the phone's settings block notifications, the group says so and opens them.
- **Lock screen and Dynamic Island (iPhone):** once the server has an APNs key (see "Lock screen tasks" below), a task you start from the phone shows on the lock screen and in the Dynamic Island while it runs: who is on it (Otto or the expert, with their picture), the current step ("Step 3 of 5" when Otto keeps a checklist) and how long it has run. When an approval or a question waits it says "Needs you" with an Open chat button; when the task ends it says "Done" with the first line of the reply (or "Didn't finish" or "Stopped"). A tap opens the chat; nothing is approved from the lock screen. With message previews off in Settings it shows only "Working…", "Needs you" and "Done". A reply you watch finish in the app takes the task off the lock screen, unless it waits on you, and signing out takes every task off.
- **Usage analytics:** Home asks once whether you'll share usage data, and nothing goes to PostHog until you allow it. A build without `EXPO_PUBLIC_POSTHOG_KEY` never asks.
- **Themes:** light and dark, following the phone's setting.

## What it does not do

Sign-up, onboarding, buying or changing a plan, adding credits, Apple sign-in on Android, choosing a model, uploading or generating an expert's picture, and deleting or uploading files from the Files page.

## Run it

1. Run the frontend and backend as usual. Sign-in needs no extra setting.
2. In this folder:

   ```sh
   pnpm install
   cp .env.example .env.local
   npx expo start
   ```

3. Press `i` for the iOS simulator or `a` for the Android emulator, or scan the QR code with Expo Go.

`localhost` only works on the iOS simulator. On the Android emulator use `10.0.2.2` in `.env.local`; on a phone use your computer's address on the local network.

### How sign-in works

The app follows the auth service's contract for installed apps in [`docs/engineering/native-mobile/backend-handoff.md`](../../docs/engineering/native-mobile/backend-handoff.md), so the web app needs no change for it:

- It signs in at `/api/auth/sign-in/email` with the `X-AutoGPT-Native: 1` header and no cookie or Origin. The answer's `set-auth-token` header is the signed session credential, which the app keeps in the phone's key store, one per server.
- It sends that credential as a bearer to the auth service only: `/api/auth/token` swaps it for the short-lived token the backend takes, `/api/auth/get-session` checks at launch that the session still stands, and `/api/auth/sign-out` ends it.
- Dictation uses a web route that reads a cookie, so for it the app sends the same credential as the session cookie.

A web app from before that contract answers a sign-in with a cookie only, and the app then says the server can't sign it in yet.

### Apple, Google and Microsoft sign-in

Apple's or Google's own sheet, or Microsoft's sign-in page in the browser sheet, hands the app an identity token. The app sends it to `/api/auth/sign-in/social` with the same marker as an email sign-in and keeps the session it gets back the same way ([`apple-sign-in.md`](../../docs/engineering/native-mobile/apple-sign-in.md)). The app keeps no Apple, Google or Microsoft session of its own.

- **Apple** shows on iOS only. The auth service needs `AUTH_APPLE_APP_BUNDLE_IDENTIFIER=co.agpt.autogpt.app`, and the App ID needs Sign in with Apple turned on (EAS turns it on when it manages the build's credentials).
- **Google** asks Google for a token issued to the web app's own client (`EXPO_PUBLIC_GOOGLE_WEB_CLIENT_ID`, the auth service's `AUTH_GOOGLE_CLIENT_ID`), so the auth service checks it as it checks the web's. In that client's Google Cloud project, add an iOS client for `co.agpt.autogpt.app` (`EXPO_PUBLIC_GOOGLE_IOS_CLIENT_ID`; the build registers its reversed ID, see `app.config.ts`) and an Android client for the package with each signing key's SHA-1 (the EAS keys and the Play app-signing key). Without the web client the app shows no Google button, and on iOS it also needs the iOS client.
- **Microsoft** opens Microsoft's page in the browser sheet and swaps the code it gets for a token itself (PKCE, no secret), using an app registration of its own in Microsoft Entra (`EXPO_PUBLIC_MICROSOFT_CLIENT_ID`, the auth service's `AUTH_MICROSOFT_NATIVE_CLIENT_ID`). Never use the web's client: it is also the backend's connections client, and a public redirect on it would let anyone swap its codes without the secret. Give the app's registration personal and work accounts, a "Mobile and desktop applications" platform with the redirect URI `autogpt-app://auth/microsoft`, and the `xms_edov` optional claim in its ID token, as the web's has. The app asks Microsoft to sign the SHA-256 of a random nonce into the token and sends the server the nonce itself; the server takes a Microsoft ID token only from the app, only for the app's client, and only with that nonce. Without the client ID the app shows no Microsoft button.
- All three need a development or store build; Expo Go shows none of them.
- A Google or Microsoft sign-in that would join an existing account for the first time, with an address the provider doesn't host (not Gmail or Outlook.com), needs a code the web emails, and the app has no page for one: the server refuses it, and the app says to sign in with the password.

### Connecting services

Sign-ins open in the phone's own browser sheet (never a WebView, which Google refuses) and come back to `autogpt-app://integrations/oauth`. That needs a web app whose `/auth/integrations/oauth_callback` and `/auth/integrations/mcp_callback` routes send sign-ins started from the app back to it; with an older web app the sheet stays on its own page until you close it. Keys, logins and MCP tokens need no web change.

On iOS the system asks before every sign-in whether the app may use the web app's domain; that prompt can't be changed. On Android, Expo Go can't receive these links, so test sign-ins in a development build (`npx expo run:android`). A sign-in on a physical phone comes back to the web app's address, so `localhost` only works on a simulator.

### Push setup

Push needs a development or store build on a real phone. A simulator gets no push token, so the app shows no push settings there.

- **iOS:** run `eas credentials` and add an APNs key for the app.
- **Android (not done yet, required):** Android push goes through Firebase, and the repo has no Firebase setup. Until someone does these steps, push works on iOS only: on Android the app hides the push sheet and the Push group, and never asks for permission. They appear once `googleServicesFile` is set.
  1. Create or pick the Firebase project for `co.agpt.autogpt.app` and download its `google-services.json`.
  2. Add `"googleServicesFile": "./google-services.json"` under `expo.android` in `app.json`. Don't add it before the file exists: a path to a missing file breaks Android builds.
  3. Get the file to EAS builds. The two usual ways are to commit it next to `app.json`, or to upload it as a file environment variable in EAS and point `googleServicesFile` at that variable (which then means an `app.config` file, since `app.json` can't read variables). Check Expo's guide at https://docs.expo.dev/push-notifications/fcm-credentials/ before choosing.
  4. Upload the project's FCM v1 service account key in the Expo dashboard, under the project's credentials.
- **Backend:** set `EXPO_PUSH_ACCESS_TOKEN`. Without it the backend sends nothing.

The newest registration owns a phone's token, so the app registers again each time it opens. That way the account signed in on the phone in hand gets its pushes.

### Lock screen tasks (Live Activities)

Needs a development or store build of version 0.4.0 or later on an iPhone with iOS 17 or later, which the widget extension needs; Expo Go has none of it. The simulator shows the activity but gets no push token, so there it never moves past "Working…".

- **How it fits together:** `modules/task-activity` is a small local Expo module. When you send a message it starts an ActivityKit activity with a push token and passes the token to `POST /api/push/live-activities` (`src/features/taskActivity/taskActivity.ts`). The backend pushes each step, "Needs you" and the end to that token through APNs, at most once every 5 seconds per task, and forgets the token when the task ends, the chat is deleted or the phone signs out. The app saves the expert's picture to the App Group `group.co.agpt.autogpt.app` for the widget to read.
- **Widget extension:** `targets/widget` is the app's one widget extension, built by `@bacons/apple-targets` at prebuild. `AutoGPTWidgets.swift` lists every widget and Live Activity in it, one per line; the Live Activity's code is in `TaskActivity*.swift`. `TaskActivityAttributes.swift` has a copy in `modules/task-activity/ios`, since ActivityKit pairs the two by type; a test keeps them the same.
- **Apple:** the App ID needs the App Group above, and so does `co.agpt.autogpt.app.widget`; EAS sets both up when it manages credentials (`eas credentials`).
- **Backend:** set `APNS_AUTH_KEY` (the contents of an APNs `.p8` key; `\n` stands for a new line), `APNS_KEY_ID` and `APNS_TEAM_ID`. `APNS_TOPIC` is the app's bundle id, and `APNS_USE_SANDBOX=true` is for a build run from Xcode, whose tokens only Apple's sandbox takes; EAS builds, internal ones included, use Apple's production service. With any of the first three blank the feature is off everywhere: the backend logs once, sends nothing and refuses tokens (`409`), and `GET /api/platform-config` says `live_activities_enabled: false`, so the app starts no activity and registers no token. The app asks again at launch and each time it comes back to the front, so setting the key in an environment turns the feature on with no app release. Signing out still ends any activity on the phone, whatever the switch says.

### Siri and Shortcuts

The actions are App Intents in the app itself, not an extension. `plugins/app-intents/withAppIntents.js` copies the Swift in `plugins/app-intents/swift` into the app target at prebuild. They need the 0.4.0 store build or later, or a development build made after they were added; Expo Go has none. A development build of 0.4.0 made before then has no widget code, so rebuild it rather than sending it an update.

Each action only opens the prompt link, so the app treats it as it treats any link. Send Message and Start Dictation list the team from `shortcut-experts.json`, a copy the app writes to its own Documents folder each time it loads your team (ids, names and roles, no token) and deletes at sign-out. The actions ask for the phone to be unlocked, and the Swift side gives that file complete file protection the first time it reads it, since JavaScript can't set one. Start Dictation leaves a one-time marker in the same folder just before it opens the link; the app starts the microphone only when that marker is under 10 seconds old, and deletes it either way.

### Home-screen widgets

The widgets never sign in or fetch anything. The app writes them a small snapshot each time it loads the Home feed (on Home, when a push arrives while the app is open, and when the app comes back to the front) and asks the phone to redraw them; it removes the snapshot at sign-out. The snapshot holds up to three items (title, kind, a short line such as "Mina · Needs you", and the chat or team page a tap opens) and no token or address. Rows open the app's own `autogpt-app://chat/<id>` and `autogpt-app://team` routes, and anything else opens Home.

- **iPhone:** a widget extension built by `@bacons/apple-targets` from `targets/widget` (iOS 17 or later). `AutoGPTWidgets.swift` lists every widget the extension holds. The app writes the snapshot to the `group.co.agpt.autogpt.app` App Group, which the app's and the extension's App IDs both need (EAS adds it when it manages the build's credentials). The extension's bundle ID is `co.agpt.autogpt.app.widget`.
- **Android:** two widgets, Ask Otto (2×2) and What needs you (4×2, showing as many rows as fit), drawn by `react-native-android-widget` from `src/features/homeWidget/android`. The snapshot sits in the app's encrypted SharedPreferences (`expo-secure-store`), and Android redraws from it every 30 minutes.
- **Dictation:** any app can open `autogpt-app://prompt?dictate=1`, so Ask Otto carries a one-time pass instead: the app keeps it in the phone's key store and puts it in the snapshot, the link starts the microphone once, and the app then swaps the pass for a new one. Without a pass (signed out, or a pass already used before the widget redrew) Ask Otto opens the composer and you tap the microphone.

They need a development or store build of version 0.4.0 or later; Expo Go has none.

## Environment

Set these in `.env.local` (see `.env.example`). Trailing slashes are dropped.

| Variable | Default | What it points at |
| --- | --- | --- |
| `EXPO_PUBLIC_FRONTEND_URL` | `http://localhost:3000` | The web app: sign-in (`/api/auth`) and the sign-up page the no-plan screen opens. |
| `EXPO_PUBLIC_API_URL` | `http://localhost:8006` | The backend: chats and experts. |
| `EXPO_PUBLIC_SENTRY_DSN` | none | Where crash and error reports go. Without it, or while developing, nothing is sent. |
| `EXPO_PUBLIC_SENTRY_ENVIRONMENT` | `production` | The Sentry environment on each report; `eas.json` sets it per profile. |
| `EXPO_PUBLIC_APP_STORE_ID` | none | The app's numeric App Store ID, for the update screen's button on iOS. Without it, iOS shows the screen with no button. |
| `EXPO_PUBLIC_POSTHOG_KEY` | none | The PostHog project key for usage analytics. Without it, the app never asks and sends nothing; while developing, it asks but sends nothing. |
| `EXPO_PUBLIC_POSTHOG_HOST` | `https://eu.i.posthog.com` | Where usage analytics go. |
| `EXPO_PUBLIC_GOOGLE_WEB_CLIENT_ID` | none | The web app's Google client, which Google issues the sign-in token to. Without it, no Google button. |
| `EXPO_PUBLIC_GOOGLE_IOS_CLIENT_ID` | none | The iOS Google client in the same Google Cloud project. Without it, no Google button on iOS. |
| `EXPO_PUBLIC_MICROSOFT_CLIENT_ID` | none | The app's own Microsoft client, which Microsoft issues the sign-in token to. Without it, no Microsoft button. |

## Builds

There is one app, AutoGPT (`co.agpt.autogpt.app`, link scheme `autogpt-app://`). The EAS profiles build it against different servers. The server addresses come from the profile's `env` in `eas.json` and are fixed when the app is built.

| Profile | Web app | Backend | Goes to |
| --- | --- | --- | --- |
| `dev` | `https://dev-builder.agpt.co` | `https://dev-server.agpt.co` | The team: an APK link on Android, an internal build on iOS |
| `production` | `https://platform.agpt.co` | `https://backend.agpt.co` | TestFlight and Play internal testing, then the same build to the stores |
| `production-apk` | `https://platform.agpt.co` | `https://backend.agpt.co` | Testers who sign in with their real accounts: an APK link on Android |

```sh
eas build --profile dev --platform android
eas build --profile production --platform all
eas build --profile production-apk --platform android
```

A `dev` build only signs in accounts that exist on the dev server. Someone with an account on platform.agpt.co gets "Wrong email or password" there; give them a `production-apk` build. It listens on the `production` channel and takes the next `versionCode`, like a `production` build.

### Variables in EAS

Builds read the profile's `env` in `eas.json`, then the EAS environment named by the profile's `environment` (`dev` reads `preview`, `production` reads `production`). Set these in the Expo dashboard, under the project's environment variables:

| Variable | Environments | Visibility | Why |
| --- | --- | --- | --- |
| `EXPO_PUBLIC_SENTRY_DSN` | preview, production | Plain text | Turns crash reporting on. It ships in the app, so it isn't a secret. |
| `SENTRY_AUTH_TOKEN` | preview, production | Secret | Lets the build upload source maps to the `autogpt-mobile` project in the `significant-gravitas` Sentry org. |
| `EXPO_PUBLIC_APP_STORE_ID` | production | Plain text | Once the App Store record exists. |
| `EXPO_PUBLIC_POSTHOG_KEY` | preview, production | Plain text | Turns usage analytics on, for people who allow it. The project key ships in the app, so it isn't a secret. |
| `EXPO_PUBLIC_POSTHOG_HOST` | preview, production | Plain text | Where usage analytics go. Without it, the EU host. |
| `EXPO_PUBLIC_GOOGLE_WEB_CLIENT_ID` | preview, production | Plain text | Turns Google sign-in on. The same value as that server's `AUTH_GOOGLE_CLIENT_ID`: dev's for preview, prod's for production. |
| `EXPO_PUBLIC_GOOGLE_IOS_CLIENT_ID` | preview, production | Plain text | Google sign-in on iOS. Changing it needs a new build, not just an update. |
| `EXPO_PUBLIC_MICROSOFT_CLIENT_ID` | preview, production | Plain text | Turns Microsoft sign-in on. The same value as that server's `AUTH_MICROSOFT_NATIVE_CLIENT_ID`: dev's for preview, prod's for production. |

### Over-the-air updates

A JavaScript-only fix can reach phones without a store release. Each profile builds on its own channel (`dev`, `production`), and an update only reaches builds of the same `version` (the `appVersion` runtime policy), so any native change needs a new version and a store build. Version 0.4.0 is one: it adds the Siri and Shortcuts actions, the iOS share extension, Android's share targets and the home-screen widgets, so 0.3.x phones get no update until they install the 0.4.0 store build. The prompt link itself is JavaScript.

```sh
pnpm update:production   # or pnpm update:dev
```

The scripts set the channel's server addresses themselves, because `eas update` doesn't read a build profile's `env`, then upload the update's source maps to Sentry (needs `SENTRY_AUTH_TOKEN` in your shell). A phone downloads an update at launch and runs it from the next launch.

### Minimum version

The backend's `MOBILE_MIN_APP_VERSION` setting (for example `0.2.0`) is the oldest app version it still lets in. The app reads it from the public `/api/platform-config` at launch and whenever it comes back to the front, before sign-in. An older app shows "Update AutoGPT" with a button to its store page and goes no further. An empty setting, the default, lets every version in. If the initial check fails or the server does not answer within four seconds, the app lets you in. A failed check on return to the foreground keeps the last answer, so an app already blocked stays blocked.

Both builds share one app ID, so a phone holds one of them at a time. On Android, moving between an APK (`dev` or `production-apk`) and the Play build means uninstalling first, because the two are signed with different keys. Only submit builds from the `production` profile to the stores.

## Scripts

- `pnpm start`: start the dev server.
- `pnpm test`: unit tests (jest-expo).
- `pnpm types`: type check.
- `pnpm lint`: lint.
- `pnpm update:dev`, `pnpm update:production`: publish an over-the-air update (see above).

CI (`.github/workflows/platform-mobile-app-ci.yml`) runs lint, types and tests on every pull request that touches this folder.

## Known limits

- Saved chats sit unencrypted in the app's own storage (SQLite) for up to a day, at most eight of them; signing out deletes them.
- Dictation uses the web app's `/api/transcribe` route, so the web server needs a transcription key; without one the app says dictation isn't available.
- The microphone and photo permission texts in `app.json` only apply in a development or store build, not in Expo Go.
- The drawer shows each expert's latest chat title, not their last message: the session list has no preview field.
- A "Needs you" action that is not a chat or the team page opens on the web.
- Attaching a file with a name already used in the same chat fails; the backend refuses it.
- File chips under a sent message are kept only until the chat reloads from the server.
- Approvals in a chat come one at a time; there is no "Approve all" or "Reject all", and a workflow run's own review steps open on the web.
- A connect card that also asks for details, and a connect that hits a paywall, send you to the web to finish.
- A routine's run history starts with this version of the backend; runs from before it don't show.
- An image from another site in a reply waits for a tap before it loads, since its address could carry data out. Videos in replies show as their names.
- Sharing from another app opens AutoGPT to show its sheet; the sheet doesn't run inside the other app. The iOS share extension only copies what was shared into the app's App Group folder and opens the app, so it never reads the sign-in, which stays in the app's own key store.
- The iOS share extension needs the `group.co.agpt.autogpt.app` App Group on both App IDs (EAS adds it when it manages the build's credentials). Sharing doesn't work in Expo Go.
- On Android, a file shared straight from the phone's own storage (not through an app such as Photos, Files or Drive) may fail to upload, because the app has no storage permission to read it.
- A shared file must fit the same 25 MB limit as an attached one.
- Siri and Shortcuts never send a message by themselves: Send Message opens the chat with the message ready, and you tap send. Any app or web page can open the prompt link, so the app never sends from it.
- Siri can't take an expert's name in the first sentence ("Message Mina in AutoGPT"); it asks who the message is for. The actions offer the team as the app last loaded it, so open the app once after hiring someone.
- The Siri and Shortcuts actions are iPhone only; on Android, only the link works.
- A lock screen task is shown only for tasks started on the phone: a routine, a subtask or a task started on the web never shows. Its step is the tool Otto is using or its checklist, not the full step list the chat shows.
- The widgets only change when the app runs: a push that arrives while the app is closed or in the background doesn't update them until you open the app. They show when they were last updated.
- A widget item with no page in the app (a workflow run, or an action that opens on the web) opens Home.
- The iPhone widget needs iOS 17 or later.
- Search matches chat titles, not the messages in them, and shows at most 10 files.
- Drafts are saved a moment after you stop typing, and at once when you leave the chat; if the app is closed within that moment, the last few characters are lost. On Android the Select Text sheet's field can still take a paste, which shows there but never reaches the message.
- A question or approval held back while you use the web app is lost if the server restarts within those three minutes; the web app already showed it.
- Only `http` and `https` links open.
- Plain HTTP only works in development; release builds need HTTPS.
- If the server can't be reached for the plan check, the app lets you in; the server still refuses chats and runs for an account with no plan, and the app checks again when it does.
