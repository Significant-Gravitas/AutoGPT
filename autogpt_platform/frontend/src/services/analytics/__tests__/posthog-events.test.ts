import { describe, expect, it } from "vitest";
import { PlannedPostHogEvent, PostHogEvent } from "../posthog-events";

// A failure here means an event name changed. PostHog cannot backfill a
// rename, so every insight built on the old name silently goes empty. Add
// new names freely; never edit an existing string.

const LIVE_EVENT_NAMES = [
  "$pageview",
  "billing_portal_opened",
  "brain_dump_canceled",
  "brain_dump_completed",
  "brain_dump_download",
  "brain_dump_insufficient_shown",
  "brain_dump_mic_failed",
  "brain_dump_permission_denied",
  "brain_dump_permission_retried",
  "brain_dump_prompt_advanced",
  "brain_dump_recovery_shown",
  "brain_dump_recovery_used",
  "brain_dump_restarted",
  "brain_dump_retry",
  "brain_dump_skipped",
  "brain_dump_started",
  "brain_dump_typed_fallback",
  "briefing_opened",
  "briefing_outcome_clicked",
  "checkout_abandoned",
  "chunk_reload_triggered",
  "connect_tools_completed",
  "connect_tools_connected",
  "connect_tools_provider_selected",
  "connect_tools_shown",
  "contextual_tip_dismissed",
  "contextual_tip_shown",
  "credential_card_never_rendered",
  "credential_oauth_flow_timed_out",
  "credential_oauth_popup_blocked",
  "credential_proceed_stuck_after_connect",
  "credential_scope_shortfall_blocked_selection",
  "detected_tool_dismissed",
  "dictation_rejected",
  "dictation_rerecorded",
  "dom_call_skipped",
  "ending_action",
  "ending_shown",
  "expert_profile_opened",
  "expert_thread_created",
  "experts_section_viewed",
  "first_run_tour_completed",
  "first_run_tour_shown",
  "first_run_tour_skipped",
  "first_run_tour_step_viewed",
  "hire_flow_abandoned",
  "hire_started",
  "home_attention_actioned",
  "home_suggestion_clicked",
  "home_suggestion_dismissed",
  "home_suggestions_collapsed",
  "home_suggestions_expanded",
  "home_task_card_shown",
  "home_task_card_skipped",
  "home_team_member_clicked",
  "home_viewed",
  "interview_ended",
  "interview_finish_failed",
  "interview_mode_chosen",
  "interview_skipped",
  "interview_start_failed",
  "interview_started",
  "intro_followup_sent",
  "intro_path",
  "later_dump_completed",
  "marketing_opted_out",
  "onboarding_step_viewed",
  "paywall_viewed",
  "plan_selected",
  "plan_viewed",
  "tab_intro_cta_clicked",
  "tab_intro_dismissed",
  "tab_intro_shown",
  "team_screen_reached",
  "tour_cta_clicked",
  "tour_scenario_completed",
  "tour_scenario_started",
  "tour_started",
  "transcription_failed",
  "trial_cancel_popup_viewed",
  "trial_offer_viewed",
  "trial_resume_clicked",
  "trial_subscribe_now_clicked",
  "visual_option_clicked",
  "voice_interview_echo",
  "voice_interview_mic_check",
  "voice_interview_mic_denied",
  "voice_interview_mic_failed",
  "voice_interview_reconnected",
  "voice_interview_resumed",
  "voice_interview_start_failed",
  "voice_mode_error",
  "voice_mode_permission_denied",
  "voice_mode_started",
  "voice_mode_stopped",
  "voice_mode_timed_out",
  "voice_recording_downloaded",
  "voice_transcribe_retried",
  "voice_turn_completed",
  "voice_turn_dropped",
  "voice_turn_sent",
  "welcome_dialog_closed",
];

const PLANNED_EVENT_NAMES: string[] = [];

// No longer sent, or renamed (SECRT-2722). The names stay reserved: reusing one would
// splice a different action onto the history PostHog already holds for it.
const RETIRED_EVENT_NAMES = [
  // The four-card first-run deck, replaced by first_run_tour_* (SECRT-3149).
  "capability_card_viewed",
  "capability_cards_completed",
  "capability_cards_skipped",
  "experiment_exposed",
  // Renamed to feature_flag_mismatched before it reached production.
  "feature_flag_mismatch",
  // Sent only by the dual flag backend, removed with LaunchDarkly (SECRT-2708).
  "feature_flag_mismatched",
  "finalize_latency_ms",
  "hire_flow_completed",
  "intro_card_dismissed",
  "intro_start_with_autopilot",
  "onboarding_expert_hired",
  "raise_door_clicked",
  // Folded into the backend's checkout_started{checkout_kind: trial}.
  "subscription_trial_checkout_started",
  // Renamed to the analytics plan's trial_offer_viewed.
  "subscription_trial_offer_viewed",
  "voice_first_sound_latency_ms",
  "voice_transcribe_latency_ms",
  // The onboarding hire step, replaced by the plan step and the hire on the
  // preparing screen (SECRT-3201).
  "expert_recommendation_clicked",
  "expert_recommended",
  "hire_all_clicked",
  "hire_step_continued",
];

describe("PostHog event names", () => {
  it("keeps every live name exactly as PostHog already stores it", () => {
    expect(Object.values(PostHogEvent).sort()).toEqual(LIVE_EVENT_NAMES);
  });

  it("keeps the planned names that are not sent yet", () => {
    expect(Object.values(PlannedPostHogEvent).sort()).toEqual(
      PLANNED_EVENT_NAMES,
    );
  });

  it("never reuses a retired name", () => {
    const names = new Set<string>([
      ...Object.values(PostHogEvent),
      ...Object.values(PlannedPostHogEvent),
    ]);
    expect(RETIRED_EVENT_NAMES.filter((name) => names.has(name))).toEqual([]);
  });

  it("never lists a planned name as live", () => {
    const live = new Set<string>(Object.values(PostHogEvent));
    expect(PLANNED_EVENT_NAMES.filter((name) => live.has(name))).toEqual([]);
  });
});
