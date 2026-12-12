import { render } from "@/tests/integrations/test-utils";
import { vi } from "vitest";
import { HomeTasks } from "../HomeTasks";
import type { HomeTasksView } from "../types";

/** Renders HomeTasks with every callback as a spy, and returns them. */
export function renderHomeTasks(
  view: HomeTasksView | null,
  status: "loading" | "error" | "ready" = "ready",
) {
  const callbacks = {
    onAnswerApprovals: vi.fn(),
    onAnswerQuestion: vi.fn(),
    onCardAction: vi.fn(),
    onNextStep: vi.fn(),
    onOpenFile: vi.fn(),
    onSkip: vi.fn(),
    onOpenInChat: vi.fn(),
    onStartIdea: vi.fn(),
    onAnotherIdea: vi.fn(),
    onOpenExpert: vi.fn(),
    onMessageExpert: vi.fn(),
    onOpenFinished: vi.fn(),
    onOpenFinishedTask: vi.fn(),
    onAcceptStarter: vi.fn(),
    onRetry: vi.fn(),
  };
  const result = render(
    <HomeTasks view={view} status={status} {...callbacks} />,
  );
  return { ...result, callbacks };
}
