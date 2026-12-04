import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import {
  getGetTaskMockHandler,
  getListChatTasksMockHandler,
} from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { ChatTasksResponse } from "@/app/api/__generated__/models/chatTasksResponse";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import type { HttpHandler } from "msw";
import { ROSTER, storyTask } from "./chatStoryFixtures";

// The mocked API behind the task stories.

/** Tasks on, the chat's tasks and approvals, the team, and a stopped
 *  task's log. `reviews` may be handlers of their own, for slow or failing
 *  approvals. */
export function storyHandlers(
  tasks: ChatTasksResponse,
  reviews: PendingHumanReviewModel[] | HttpHandler = [],
) {
  return [
    getGetFeatureFlagsMockHandler({
      flags: { "expert-tasks": true },
      configured: true,
    }),
    getListChatTasksMockHandler(tasks),
    getListExpertIdentitiesMockHandler(ROSTER),
    Array.isArray(reviews)
      ? getGetV2GetPendingReviewsForChatSessionMockHandler(reviews)
      : reviews,
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler([]),
    getGetTaskMockHandler({
      ...storyTask({ status: "CANCELLED", live_status: "CANCELLED" }),
      events: [
        {
          id: "e1",
          kind: "cancelled",
          data: { reason: "untracked" },
          created_at: new Date(),
        },
      ],
    }),
  ];
}
