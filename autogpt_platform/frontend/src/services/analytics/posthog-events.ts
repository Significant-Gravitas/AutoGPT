// Every PostHog event name the browser sends, in one place. What each one
// means, who sends it and which properties it carries is in
// docs/engineering/tracking-plan.md; the backend's list is
// backend/util/posthog_events.py.
//
// The names follow the product analytics plan ("Every Second Counts"). Never
// change a value here. PostHog stores the raw string, so a rename orphans
// every insight and funnel built on the old name and cannot be backfilled.
// __tests__/posthog-events.test.ts pins the values and reserves the names
// retired or renamed in SECRT-2722.
//
// Plain `as const` objects rather than enums so a string literal at a call
// site still type-checks against the list. Call sites do pass literals, so
// a rename has to search for the old string beyond this file.

export const PageEvent = {
  PAGEVIEW: "$pageview",
} as const;

// Ops signal, not a user action: a tab on an older build could not load or
// find code on demand after a deploy, and reloaded to pick up the current build.
export const DeploySkewEvent = {
  CHUNK_RELOAD_TRIGGERED: "chunk_reload_triggered",
} as const;

// Ops signal, not a user action: a removeChild or insertBefore naming a node
// that was no longer the parent's child was skipped rather than crash the
// page. A page translator replacing React's text is the expected cause; our
// own code calling them on the wrong parent fires it too. Once per page load.
export const PageTranslatorEvent = {
  DOM_CALL_SKIPPED: "dom_call_skipped",
} as const;

// Marketing email refusals made in the app. `surface` says where; the
// refusal itself is stored on the user (`marketingOptOutAt`).
export const MarketingConsentEvent = {
  // `surface: "signup"`: "opt out" in the legal line under the signup buttons
  // was clicked (not Undo). Nothing else rides along: there is no user yet,
  // so it only measures the opt-out rate.
  MARKETING_OPTED_OUT: "marketing_opted_out",
} as const;

export const ExpertsFunnelEvent = {
  EXPERTS_SECTION_VIEWED: "experts_section_viewed",
  HOME_VIEWED: "home_viewed",
  BRIEFING_OPENED: "briefing_opened",
  EXPERT_PROFILE_OPENED: "expert_profile_opened",
  HIRE_STARTED: "hire_started",
  EXPERT_THREAD_CREATED: "expert_thread_created",
  BRIEFING_OUTCOME_CLICKED: "briefing_outcome_clicked",
  HOME_ATTENTION_ACTIONED: "home_attention_actioned",
  HOME_TEAM_MEMBER_CLICKED: "home_team_member_clicked",
  // The greeting's suggested first tasks, on the greeting (`surface: intro`)
  // or under the Home composer (`surface: home`).
  HOME_SUGGESTION_CLICKED: "home_suggestion_clicked",
  HOME_SUGGESTION_DISMISSED: "home_suggestion_dismissed",
  // Hide / Show on the suggested tasks under the Home composer: the list
  // folded away or brought back, with how many rows were still open. Nothing
  // is written to the tasks.
  HOME_SUGGESTIONS_COLLAPSED: "home_suggestions_collapsed",
  HOME_SUGGESTIONS_EXPANDED: "home_suggestions_expanded",
  // Tasks on Home (SECRT-3924): a task's card came to the front, once per
  // card a visit, and Skip on it. Only Home with tasks on renders them.
  // Answers are the server's `expert_task_answered` with `surface: home`.
  HOME_TASK_CARD_SHOWN: "home_task_card_shown",
  HOME_TASK_CARD_SKIPPED: "home_task_card_skipped",
} as const;

export const HireFlowEvent = {
  HIRE_FLOW_ABANDONED: "hire_flow_abandoned",
} as const;

export const BrainDumpEvent = {
  BRAIN_DUMP_STARTED: "brain_dump_started",
  // `finalize_latency_ms` on this and on `transcription_failed` is the
  // wall-clock of the `finalizeBrainDump()` round trip: virus scan, storage,
  // transcription and extraction. The upload flush finishes before it starts.
  BRAIN_DUMP_COMPLETED: "brain_dump_completed",
  BRAIN_DUMP_CANCELED: "brain_dump_canceled",
  BRAIN_DUMP_SKIPPED: "brain_dump_skipped",
  BRAIN_DUMP_RECOVERY_SHOWN: "brain_dump_recovery_shown",
  BRAIN_DUMP_RECOVERY_USED: "brain_dump_recovery_used",
  BRAIN_DUMP_RETRY: "brain_dump_retry",
  BRAIN_DUMP_RESTARTED: "brain_dump_restarted",
  BRAIN_DUMP_DOWNLOAD: "brain_dump_download",
  BRAIN_DUMP_PERMISSION_DENIED: "brain_dump_permission_denied",
  // Every failure to open the microphone, a denial included, with the
  // browser's `error_name` (NotFoundError, NotReadableError, …).
  BRAIN_DUMP_MIC_FAILED: "brain_dump_mic_failed",
  BRAIN_DUMP_TYPED_FALLBACK: "brain_dump_typed_fallback",
  // The "not enough" screen showed, after a voice or typed take, with the
  // `mode`, the gate's `error_code`, whether "You" showed any text (`heard`),
  // the kind of take Jev picked for it (`reply_kind`; `other` and null both
  // show the default line) and the role's `prompt_set`. Talk, Write and a skip on that screen
  // (Continue without it or Skip for now) send `from: "insufficient"` on
  // `brain_dump_restarted`, `brain_dump_typed_fallback` and
  // `brain_dump_skipped`, and a take or text completed after it sends
  // `follow_up: true` on `brain_dump_completed`.
  BRAIN_DUMP_INSUFFICIENT_SHOWN: "brain_dump_insufficient_shown",
  // The "Otto might ask" prompt moved on, by its timer (`via: auto`) or
  // "Another question" (`click`), with the `screen`, the `prompt_index` now
  // shown and the role's `prompt_set`. Never sent for the first prompt.
  BRAIN_DUMP_PROMPT_ADVANCED: "brain_dump_prompt_advanced",
  // A way back to Talk after the microphone was refused: `result` is what
  // the browser answered (`granted`, `denied`, or `unavailable` for any
  // other mic error), `via` is the link used or `permission_change` when
  // the user allowed the site in its settings. `permission_state` is the
  // Permissions API state when the retry began, or the one it changed to
  // for `permission_change`; `unknown` where the API is missing.
  BRAIN_DUMP_PERMISSION_RETRIED: "brain_dump_permission_retried",
  // The first-run intro shown on the first copilot landing ended (finished
  // or skipped). Since SECRT-3149 that intro is the guided walkthrough
  // (first_run_tour_*); the name is kept so the funnel stays continuous.
  WELCOME_DIALOG_CLOSED: "welcome_dialog_closed",
  TRANSCRIPTION_FAILED: "transcription_failed",
  INTRO_PATH: "intro_path",
  // The user's first real message after seeing the intro card — the
  // signal that the card actually started a conversation. The suggested
  // prompts rendered beneath it are personalised from the same dump, so
  // this covers both a suggestion click and a typed reply.
  INTRO_FOLLOWUP_SENT: "intro_followup_sent",
  LATER_DUMP_COMPLETED: "later_dump_completed",
} as const;

// The onboarding plan (SECRT-3201): the plan + trial step, where the team
// and the first tasks are proposed. The hire of that team once the trial is
// confirmed is an outcome, so the backend sends it (`plan_experts_hired`,
// and `expert_hired` with `via: plan`).
export const PlanEvent = {
  // Once per mount of the plan step, when the plan first renders. `gave_up`
  // is true when the 30 s wait ran out before a plan was shown (the step then
  // settles the plan); `plan_source` says whose plan that was.
  PLAN_VIEWED: "plan_viewed",
} as const;

// The guided first run over the real UI (SECRT-3149), opened by itself after
// onboarding (`source: auto`) or replayed from the profile menu
// (`source: menu`), and the one-time tips that follow it.
export const FirstRunEvent = {
  FIRST_RUN_TOUR_SHOWN: "first_run_tour_shown",
  // Each step reached, with the target it actually pointed at, so a step
  // that keeps falling back (no wallet, no first tasks) shows up.
  FIRST_RUN_TOUR_STEP_VIEWED: "first_run_tour_step_viewed",
  // "Start here" on the last step.
  FIRST_RUN_TOUR_COMPLETED: "first_run_tour_completed",
  // Skip, Escape or the close button, at `step_id`.
  FIRST_RUN_TOUR_SKIPPED: "first_run_tour_skipped",
  CONTEXTUAL_TIP_SHOWN: "contextual_tip_shown",
  CONTEXTUAL_TIP_DISMISSED: "contextual_tip_dismissed",
} as const;

export const TabIntroEvent = {
  TAB_INTRO_SHOWN: "tab_intro_shown",
  // The card's primary CTA was used, as opposed to any of the ways out
  // ("Got it", Escape, the backdrop) that all land on `tab_intro_dismissed`.
  TAB_INTRO_CTA_CLICKED: "tab_intro_cta_clicked",
  TAB_INTRO_DISMISSED: "tab_intro_dismissed",
} as const;

export const VoiceModeEvent = {
  // Enabled from the composer. `entry` says whether a chat already existed,
  // since starting one costs a session-creation round trip first.
  VOICE_MODE_STARTED: "voice_mode_started",
  // Left deliberately: the toggle, or Stop during a reply.
  VOICE_MODE_STOPPED: "voice_mode_stopped",
  // Closed by the silence timeout rather than by the user. A high share
  // here means the timeout is too short, which is exactly the complaint
  // that moved the VAD from 700 ms to 1540 ms.
  VOICE_MODE_TIMED_OUT: "voice_mode_timed_out",
  // A completed turn: heard, transcribed, sent. `turn_index` counts within
  // the session, so a histogram shows whether anyone gets past one.
  // `transcribe_latency_ms` is speech end to transcript in hand: the number
  // that decides whether streaming STT is worth building.
  VOICE_TURN_SENT: "voice_turn_sent",
  // Heard something and threw it away — VAD misfire, or filler/hallucination
  // like Whisper's "Thank you." on silence. Splits by `reason`.
  VOICE_TURN_DROPPED: "voice_turn_dropped",
  // The mic reopened after a reply finished playing: a full loop closed.
  // `first_sound_latency_ms` is speech end to the first spoken word.
  VOICE_TURN_COMPLETED: "voice_turn_completed",
  // The user asked for a failed transcription to be tried again. Against
  // `voice_turn_dropped{reason:transcribe_failed}` this says how many of those
  // dropped turns the user actually got back.
  VOICE_TRANSCRIBE_RETRIED: "voice_transcribe_retried",
  // Gave up on transcription and took the audio instead. Rare by design: a
  // run of these means retrying is not working.
  VOICE_RECORDING_DOWNLOADED: "voice_recording_downloaded",
  VOICE_MODE_PERMISSION_DENIED: "voice_mode_permission_denied",
  // Synthesis or the VAD failed. `stage` says which.
  VOICE_MODE_ERROR: "voice_mode_error",
} as const;

// Dictation from the chat composer's mic, outside voice mode.
export const DictationEvent = {
  // The transcription API could not read a recording, so the composer offers
  // "Record again" in place of Retry.
  DICTATION_REJECTED: "dictation_rejected",
  // A new recording started while that rejection was on screen. Against
  // `dictation_rejected` this says how many users recover by speaking again.
  DICTATION_RERECORDED: "dictation_rerecorded",
} as const;

export const CredentialConnectionFailureEvent = {
  // The provider is absent from the loaded provider map, so the card's row
  // for it never renders at all.
  CREDENTIAL_CARD_NEVER_RENDERED: "credential_card_never_rendered",
  // Popup and the new-tab fallback were both blocked: there is no way in.
  CREDENTIAL_OAUTH_POPUP_BLOCKED: "credential_oauth_popup_blocked",
  CREDENTIAL_OAUTH_FLOW_TIMED_OUT: "credential_oauth_flow_timed_out",
  // Connected, stored, and then refused by the card because the provider
  // granted less than the block asked for.
  CREDENTIAL_SCOPE_SHORTFALL_BLOCKED_SELECTION:
    "credential_scope_shortfall_blocked_selection",
  // A sign-in completed on this card and the credential never reached it.
  CREDENTIAL_PROCEED_STUCK_AFTER_CONNECT:
    "credential_proceed_stuck_after_connect",
} as const;

export const TrialEvent = {
  TRIAL_OFFER_VIEWED: "trial_offer_viewed",
  TRIAL_CANCEL_POPUP_VIEWED: "trial_cancel_popup_viewed",
  TRIAL_RESUME_CLICKED: "trial_resume_clicked",
  TRIAL_SUBSCRIBE_NOW_CLICKED: "trial_subscribe_now_clicked",
} as const;

export const TourEvent = {
  TOUR_STARTED: "tour_started",
  TOUR_SCENARIO_STARTED: "tour_scenario_started",
  TOUR_SCENARIO_COMPLETED: "tour_scenario_completed",
  TOUR_CTA_CLICKED: "tour_cta_clicked",
} as const;

export const OnboardingEvent = {
  ONBOARDING_STEP_VIEWED: "onboarding_step_viewed",
} as const;

// The onboarding interview (SECRT-3362), typed or on a call. `mode` is
// `text` for the typed interview and `voice` for a call.
export const InterviewEvent = {
  // A call went live: `mode` (`voice`), the seconds from the microphone to
  // the call's start answering (`mint_s`), the browser in its room (`room_s`)
  // and the relay's `ready` (`ready_s`), and what the browser applied to the
  // microphone (`echo_cancellation`, `noise_suppression`, `auto_gain_control`).
  // A typed start answered with an interview that is open sends `mode`
  // (`text`) alone, once per interview in a tab.
  INTERVIEW_STARTED: "interview_started",
  // A call ended: `mode`, the relay's `reason`, `elapsed_s` and Otto's
  // `turns`, and how his speech fared in the call's room (`concealed_share`,
  // `silent_concealed_share`, `packets_lost`, `jitter_ms_max`, `rtt_ms_max`).
  // A call lost on the way is reported once its end is known. The typed
  // interview open in the tab is reported once it is first seen over:
  // `mode` (`text`), `reason` (`user_done` from "I'm done", else `closed`)
  // and `turns` (how many times the person answered), once per interview.
  INTERVIEW_ENDED: "interview_ended",
  // A typed start failed: `mode` (`text`) and the `kind` its message is
  // chosen by (`busy`, `unavailable`, `failed`). Never sent for a start
  // refused because a call holds the interview: that call shows instead.
  INTERVIEW_START_FAILED: "interview_start_failed",
  // A finish gave up, typed or after a call: `mode` and the `kind` its
  // message is chosen by (`busy`, `failed`).
  INTERVIEW_FINISH_FAILED: "interview_finish_failed",
  // The person picked how to do the interview: `mode` `voice` when Talk to
  // Otto is pressed on the choice (before any microphone check or call
  // start), `text` from Type instead on the choice or the microphone check.
  // Typing that opens for any other reason sends nothing.
  INTERVIEW_MODE_CHOSEN: "interview_mode_chosen",
  // Skip on the interview step: `mode` (what was on the step), `from`
  // (`choice`, `typed`, or a call's `ending`) and whether the person had
  // `answered` Otto at least once. A call's ending also sends
  // `ending_action` with `action: skip`.
  INTERVIEW_SKIPPED: "interview_skipped",
  // LiveKit got a call's audio back after `gap_s`.
  VOICE_INTERVIEW_RECONNECTED: "voice_interview_reconnected",
  // A call's control socket re-attached after `gap_s`.
  VOICE_INTERVIEW_RESUMED: "voice_interview_resumed",
  // The relay found Otto's voice coming back through the person's
  // microphone (`by`): its probe of his first turn, or speech it overheard
  // while he played that was his own words. The call stops listening while
  // he is audible.
  VOICE_INTERVIEW_ECHO: "voice_interview_echo",
  VOICE_INTERVIEW_MIC_DENIED: "voice_interview_mic_denied",
  // Every failure to open the microphone for a call, a rejoin, the
  // microphone check or a retry after a refusal, a denial included, with the
  // browser's `error_name` (NotAllowedError, NotFoundError, …).
  VOICE_INTERVIEW_MIC_FAILED: "voice_interview_mic_failed",
  // The microphone check before a call after one that heard nothing ended:
  // `outcome` `heard` (the call starts), `unheard` (nothing in its window),
  // `cancelled` (Cancel or Type instead) or `refused` (the browser refused
  // the microphone).
  VOICE_INTERVIEW_MIC_CHECK: "voice_interview_mic_check",
  // A call that never went live: the browser could not join its room
  // (`stage` `room`, `why` `timeout`, `refused` or `failed`), the relay ended
  // it before `ready` (`relay`, `why` its end reason), the browser cannot
  // make calls (`browser`, `why` `unsupported`, or `sdk` when the room's SDK
  // did not load), the server refused the start (`server`, `why` `busy` for
  // a limit, `spent` for a spent voice budget, `unavailable` or `failed`; or
  // `off` when voice is off for the person and typing opens), or the call's
  // control socket closed before `ready` after its retries (`socket`, `why`
  // the close code, or `closed`).
  VOICE_INTERVIEW_START_FAILED: "voice_interview_start_failed",
  // An ending showed (`ending`), and what the person chose on it (`action`).
  // A call's ending names its kind; the typed interview's is `team`, sent
  // once per interview open in the tab.
  ENDING_SHOWN: "ending_shown",
  ENDING_ACTION: "ending_action",
  // The person left the interview for their team: `mode`, `path`.
  TEAM_SCREEN_REACHED: "team_screen_reached",
} as const;

export const MonetizationEvent = {
  PAYWALL_VIEWED: "paywall_viewed",
  PLAN_SELECTED: "plan_selected",
  BILLING_PORTAL_OPENED: "billing_portal_opened",
  CHECKOUT_ABANDONED: "checkout_abandoned",
} as const;

export const VisualAnswerEvent = {
  // An option card in one of Otto's visual answers was clicked.
  VISUAL_OPTION_CLICKED: "visual_option_clicked",
} as const;

export const ConnectToolsEvent = {
  // The "Connect your tools" surface finished loading its provider list
  // (`surface`: `onboarding_step` | `tour_dialog`, plus recommendation counts).
  CONNECT_TOOLS_SHOWN: "connect_tools_shown",
  // A user clicked a provider card or inbox chip to start connecting it.
  CONNECT_TOOLS_PROVIDER_SELECTED: "connect_tools_provider_selected",
  // A tool connection succeeded inside Connect Tools (`surface`, `provider_id`,
  // `origin`, `auth_method`, `is_mcp`, `connected_count_in_session`).
  CONNECT_TOOLS_CONNECTED: "connect_tools_connected",
  // The user finished, skipped, or dismissed the Connect Tools surface.
  CONNECT_TOOLS_COMPLETED: "connect_tools_completed",
  // The user removed an inbox-detected tool chip during the interview.
  DETECTED_TOOL_DISMISSED: "detected_tool_dismissed",
} as const;

export const PostHogEvent = {
  ...PageEvent,
  ...DeploySkewEvent,
  ...PageTranslatorEvent,
  ...MarketingConsentEvent,
  ...ExpertsFunnelEvent,
  ...HireFlowEvent,
  ...BrainDumpEvent,
  ...PlanEvent,
  ...FirstRunEvent,
  ...TabIntroEvent,
  ...VoiceModeEvent,
  ...DictationEvent,
  ...VisualAnswerEvent,
  ...ConnectToolsEvent,
  ...CredentialConnectionFailureEvent,
  ...TrialEvent,
  ...TourEvent,
  ...OnboardingEvent,
  ...InterviewEvent,
  ...MonetizationEvent,
} as const;

// In the tracking plan and NOT sent yet. Move a name into its group above in
// the change that starts sending it.
export const PlannedPostHogEvent: Record<string, string> = {};

export type EventName<Group extends Record<string, string>> =
  Group[keyof Group];
