import type { QueryClient } from "@tanstack/react-query";
import { vi } from "vitest";
import type { SuggestedTask } from "@/app/api/__generated__/models/suggestedTask";
import type { useSuggestedTasks } from "@/app/(platform)/copilot/components/SuggestedTasks/useSuggestedTasks";
import { render } from "@/tests/integrations/test-utils";
import { HomeTasksFeed } from "../components/HomeTasksFeed/HomeTasksFeed";

type Suggestions = ReturnType<typeof useSuggestedTasks>;

/** The suggestions list as EmptySession hands it over, with its send spied. */
export function fakeSuggestions(
  overrides: Partial<Suggestions> = {},
): Suggestions {
  return {
    isStored: true,
    allTasks: [] as SuggestedTask[],
    tasks: [] as SuggestedTask[],
    experts: [],
    expertsById: new Map(),
    isRosterLoaded: true,
    sendingId: null,
    sendTask: vi.fn(),
    removeTask: vi.fn(),
    ...overrides,
  };
}

/** Home's tasks section alone, reading the feed the test serves. */
export function renderTasksFeed(
  suggestions = fakeSuggestions(),
  { queryClient }: { queryClient?: QueryClient } = {},
) {
  const onMessageExpert = vi.fn();
  const result = render(
    <HomeTasksFeed
      suggestions={suggestions}
      canStartIdeas
      onMessageExpert={onMessageExpert}
    />,
    { queryClient },
  );
  return { ...result, suggestions, onMessageExpert };
}
