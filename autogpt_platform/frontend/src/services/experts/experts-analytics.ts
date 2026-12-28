// Experts + home funnel events (SECRT-2526 / SECRT-2552). Capture is
// best-effort: a blocked analytics host must never break a hire, a briefing, or
// a home render. The breadcrumb puts the same step on the timeline of any
// error Sentry records afterwards.

import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import {
  ExpertsFunnelEvent,
  HireFlowEvent,
  type EventName,
} from "@/services/analytics/posthog-events";
import type { HireRequestSurface } from "@/app/api/__generated__/models/hireRequestSurface";
import type { HomeFeedTasksGroup } from "@/app/api/__generated__/models/homeFeedTasksGroup";
import type { HomeTaskCardKind } from "@/app/api/__generated__/models/homeTaskCardKind";
import type { ExpertThreadSource } from "@/services/experts/expert-thread-source";
import * as Sentry from "@sentry/nextjs";
import posthog from "posthog-js";

export type FunnelViewEvent =
  | typeof ExpertsFunnelEvent.EXPERTS_SECTION_VIEWED
  | typeof ExpertsFunnelEvent.HOME_VIEWED
  | typeof ExpertsFunnelEvent.BRIEFING_OPENED;

/** What both Home task card events carry: ids, the card's kind and place,
 *  counts and the tasks group. Never the card's words. */
export interface HomeTaskCardEventProperties {
  task_id: string;
  card_kind: HomeTaskCardKind;
  /** 0-based place among the open cards when it happened, skipped cards at
   *  the back; cards answered on this page or elsewhere are not open. */
  position: number;
  /** How many cards were open. */
  cards_total: number;
  /** How many other waiting items the card holds up. */
  holds: number;
  /** The Expert who has the task; null is Otto. */
  expert_id: string | null;
  owner: "expert" | "otto";
  /** How tasks are on for the account: the test arm ("on") or the flag. */
  tasks_group: NonNullable<HomeFeedTasksGroup>;
  /** Set for the test arm, so PostHog experiments can read it. */
  "$feature/expert-tasks-test"?: "on";
}

interface FunnelEventProperties {
  [ExpertsFunnelEvent.EXPERT_PROFILE_OPENED]: { template_id: string };
  [ExpertsFunnelEvent.HIRE_STARTED]: {
    template_id: string;
    surface: NonNullable<HireRequestSurface>;
  };
  [ExpertsFunnelEvent.EXPERT_THREAD_CREATED]: {
    expert_id: string;
    thread_source?: ExpertThreadSource;
  };
  [ExpertsFunnelEvent.BRIEFING_OUTCOME_CLICKED]: { status: string };
  [ExpertsFunnelEvent.HOME_ATTENTION_ACTIONED]: {
    kind: string;
    action: "approve" | "decline" | HomeTeamExpertAction["action"];
  };
  [ExpertsFunnelEvent.HOME_TEAM_MEMBER_CLICKED]: { expert_id: string };
  [ExpertsFunnelEvent.HOME_SUGGESTION_CLICKED]: {
    position: number;
    surface: "intro" | "home";
    remaining: number;
    owner: "expert" | "otto";
    expert_template_id: string | null;
    /** 0-based index in the stored (ranked) order. */
    rank: number;
  };
  [ExpertsFunnelEvent.HOME_SUGGESTION_DISMISSED]: {
    position: number;
    surface: "intro" | "home";
    remaining: number;
    // "all" was Hide all, which is gone; the key stays for old insights.
    scope: "one";
  };
  [ExpertsFunnelEvent.HOME_SUGGESTIONS_COLLAPSED]: { open: number };
  [ExpertsFunnelEvent.HOME_SUGGESTIONS_EXPANDED]: { open: number };
  [ExpertsFunnelEvent.HOME_TASK_CARD_SHOWN]: HomeTaskCardEventProperties & {
    /** Skipped before, on this page or another visit. */
    skipped: boolean;
  };
  [ExpertsFunnelEvent.HOME_TASK_CARD_SKIPPED]: HomeTaskCardEventProperties;
}

type FunnelEvent = FunnelViewEvent | keyof FunnelEventProperties;

export function trackFunnel(event: FunnelViewEvent): void;
export function trackFunnel<Event extends keyof FunnelEventProperties>(
  event: Event,
  properties: FunnelEventProperties[Event],
): void;

export function trackFunnel(
  event: FunnelEvent,
  properties?: Record<string, unknown>,
) {
  // Separate boundaries: a breadcrumb failure must not cost the capture.
  try {
    Sentry.addBreadcrumb({
      category: "funnel",
      message: event,
      data: properties ?? {},
      level: "info",
    });
  } catch {
    // Analytics is never worth a broken interaction.
  }

  try {
    posthog.capture(event, properties);
  } catch {
    // Analytics is never worth a broken interaction.
  }
}

type ExpertsEvent = EventName<typeof HireFlowEvent>;

export function trackExperts(
  event: ExpertsEvent,
  properties?: Record<string, unknown>,
) {
  try {
    posthog.capture(event, properties);
  } catch {
    // Analytics is never worth a broken hire.
  }
}
