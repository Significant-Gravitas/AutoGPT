import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import { getListChatTasksMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { ChatTasksResponse } from "@/app/api/__generated__/models/chatTasksResponse";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import type { HttpHandler } from "msw";
import { ROSTER } from "./chatStoryFixtures";

// The mocked API behind the task stories.

/** Tasks on, the chat's tasks and approvals, and the team. `reviews` may be
 *  handlers of their own, for slow or failing approvals. The task email
 *  reaches the person. */
export function storyHandlers(
  tasks: Pick<ChatTasksResponse, "tasks" | "pointers">,
  reviews: PendingHumanReviewModel[] | HttpHandler = [],
) {
  return [
    getGetFeatureFlagsMockHandler({
      flags: { "expert-tasks": true },
      configured: true,
    }),
    getListChatTasksMockHandler({ ...tasks, email_reachable: true }),
    getListExpertIdentitiesMockHandler(ROSTER),
    Array.isArray(reviews)
      ? getGetV2GetPendingReviewsForChatSessionMockHandler(reviews)
      : reviews,
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler([]),
  ];
}
