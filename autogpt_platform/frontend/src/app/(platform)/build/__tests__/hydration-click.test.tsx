import { getGetV2GetSpecificBlocksMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import { getGetV1ListUserGraphsMockHandler200 } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { ServerUserSeed } from "@/components/auth/ServerUserSeed";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { useState } from "react";
import { hydrateRoot, type Root } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { setTabIntroSeen } from "../../components/TabIntroCard/helpers";
import Shepherd from "shepherd.js";
import BuilderPage from "../page";
import { useTutorialStore } from "../stores/tutorialStore";

// The page reads the user from the real auth store, which the layout's
// ServerUserSeed fills once the page has hydrated.
vi.mock("@/lib/auth/hooks/useAuth", async () => {
  const { useAuthStore } = await import("@/lib/auth/hooks/useAuthStore");
  return {
    useAuth: () => {
      const user = useAuthStore((state) => state.user);
      return { user, isLoggedIn: Boolean(user), isUserLoading: !user };
    },
  };
});

// The websocket only reports run progress; a stand-in keeps the real client
// from opening one.
vi.mock("@/lib/autogpt-server-api/context", () => {
  const api = {
    connectWebSocket: () => Promise.resolve(),
    disconnectWebSocket: () => undefined,
    onWebSocketMessage: () => () => undefined,
    onWebSocketConnect: () => () => undefined,
    onWebSocketDisconnect: () => () => undefined,
    subscribeToGraphExecution: () => Promise.resolve(),
  };
  return {
    BackendAPIProvider: ({ children }: { children: unknown }) => children,
    useBackendAPI: () => api,
  };
});

// IndexedDB does not exist in happy-dom.
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async () => undefined,
      get: async () => undefined,
      delete: async () => undefined,
    },
  },
  cleanupExpiredDrafts: async () => 0,
}));

const USER = { id: "user-1", email: "user-1@example.com" } as User;

let root: Root | null = null;
const containers: HTMLElement[] = [];
const initialAuthState = useAuthStore.getState();
const actEnvironment = globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean };
const wasActEnvironment = actEnvironment.IS_REACT_ACT_ENVIRONMENT;

beforeEach(() => {
  setTabIntroSeen("build", USER.id);
  server.use(
    getGetV2GetSpecificBlocksMockHandler200([]),
    getGetV1ListUserGraphsMockHandler200([]),
  );
});

afterEach(async () => {
  Shepherd.activeTour?.cancel();
  actEnvironment.IS_REACT_ACT_ENVIRONMENT = wasActEnvironment;
  await act(async () => root?.unmount());
  root = null;
  for (const container of containers.splice(0)) container.remove();
  useAuthStore.setState(initialAuthState, true);
  useTutorialStore.getState().setIsTutorialRunning(false);
  window.localStorage.clear();
});

test("a click on Start Tutorial while the builder hydrates starts the tutorial", () => {
  const container = document.createElement("div");
  container.innerHTML = renderToString(<BuilderLoad />);
  document.body.appendChild(container);
  containers.push(container);
  const tutorialButton = container.querySelector<HTMLButtonElement>(
    '[data-id="tutorial-button"]',
  );
  if (!tutorialButton)
    throw new Error("the server HTML has no tutorial button");

  // Outside act, so the click lands while the page is still dehydrated, as a
  // click on a slow machine does: React hydrates on the spot, then replays it.
  actEnvironment.IS_REACT_ACT_ENVIRONMENT = false;
  const hydrationErrors: string[] = [];
  root = hydrateRoot(container, <BuilderLoad />, {
    onRecoverableError: (error) => hydrationErrors.push(String(error)),
  });
  tutorialButton.dispatchEvent(
    new MouseEvent("click", { bubbles: true, cancelable: true }),
  );

  expect(hydrationErrors).toEqual([]);
  expect(useAuthStore.getState().user?.id).toBe(USER.id);
  expect(useTutorialStore.getState().isTutorialRunning).toBe(true);
});

// The builder as the platform layout serves it to a signed-in user. The server
// and the browser each get their own query client, as in the app.
function BuilderLoad() {
  const [queryClient] = useState(
    () => new QueryClient({ defaultOptions: { queries: { retry: false } } }),
  );
  return (
    <QueryClientProvider client={queryClient}>
      <NuqsTestingAdapter hasMemory>
        <OnboardingProvider>
          <TooltipProvider>
            <ServerUserSeed user={USER} />
            <BuilderPage />
          </TooltipProvider>
        </OnboardingProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>
  );
}
