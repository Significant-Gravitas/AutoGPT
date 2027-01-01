import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig } from "framer-motion";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { act, type ComponentType, type ReactNode } from "react";
import { hydrateRoot } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { expect, it, onTestFinished, vi } from "vitest";

import { APIKeyListSkeleton } from "@/app/(platform)/settings/api-keys/components/APIKeyListSkeleton/APIKeyListSkeleton";
import { FadeIn } from "@/components/atoms/FadeIn/FadeIn";
import { RevealItem } from "@/components/atoms/Reveal/Reveal";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { AppSidebar } from "@/components/layout/AppSidebar/AppSidebar";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { BackendAPIProvider } from "@/lib/autogpt-server-api/context";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { ProActivationProvider } from "@/services/pro-activation/ProActivationProvider";

// The server can't know that somebody asked for less motion, so its HTML holds
// the start of every entrance. The browser knows from its first render on.
const isReduced = vi.hoisted(() => ({ current: false }));
vi.mock("framer-motion", async (importOriginal) => ({
  ...(await importOriginal<typeof import("framer-motion")>()),
  useReducedMotion: () => isReduced.current,
}));

// Hidden, blurred, moved or shrunk.
const NOT_AT_REST =
  /opacity:\s*0(?![.\d])|blur\((?!0px)|translate\w*\((?!0)|scale\((?!1\))/;

function notAtRest(container: Element) {
  return [...container.querySelectorAll("[style]")]
    .map((element) => element.getAttribute("style") ?? "")
    .filter((style) => NOT_AT_REST.test(style));
}

function Providers({ children }: { children: ReactNode }) {
  return (
    <MotionConfig reducedMotion="user">
      <QueryClientProvider client={new QueryClient()}>
        <NuqsTestingAdapter>
          <BackendAPIProvider>
            <OnboardingProvider>
              <TooltipProvider>
                <ProActivationProvider>{children}</ProActivationProvider>
              </TooltipProvider>
            </OnboardingProvider>
          </BackendAPIProvider>
        </NuqsTestingAdapter>
      </QueryClientProvider>
    </MotionConfig>
  );
}

/** What the server sent, and the same once the browser has taken it over. */
async function loadWithReducedMotion(children: ReactNode) {
  const ui = <Providers>{children}</Providers>;
  const container = document.createElement("div");
  document.body.append(container);
  onTestFinished(() => container.remove());

  isReduced.current = false;
  container.innerHTML = renderToString(ui);
  const sent = notAtRest(container);
  // Nothing in it moves, so there is nothing to be left behind.
  if (sent.length === 0) return { container, sent };

  isReduced.current = true;
  const root = await act(async () => hydrateRoot(container, ui));
  onTestFinished(() => act(async () => root.unmount()));
  return { container, sent };
}

it.each([
  ["the sidebar", <AppSidebar key="it" />],
  ["a loading list of API keys", <APIKeyListSkeleton key="it" />],
  ["Reveal", <RevealItem key="it">Hello</RevealItem>],
  [
    "Reveal without its blur",
    <RevealItem key="it" blur={false}>
      Hello
    </RevealItem>,
  ],
  ["FadeIn", <FadeIn key="it">Hello</FadeIn>],
])("%s comes to rest with reduced motion", async (_, ui) => {
  const { container, sent } = await loadWithReducedMotion(
    <SidebarProvider>{ui}</SidebarProvider>,
  );
  expect(sent).not.toEqual([]);
  await vi.waitFor(() => expect(notAtRest(container)).toEqual([]));
});

type Page = ComponentType<Record<string, unknown>>;
// Left out: the staff's and the team's own pages, onboarding, of which the
// server sends a spinner, and shared pages, which need a token.
const sources = import.meta.glob<string>(
  [
    "../../../app/**/page.tsx",
    "../../../app/**/layout.tsx",
    "!../../../app/**/admin/*/**",
    "!../../../app/**/dev/**",
    "!../../../app/**/styleguide/**",
    "!../../../app/**/onboarding/**",
    "!../../../app/**/share/**",
  ],
  { query: "?raw", import: "default", eager: true },
);
const modules = import.meta.glob<{ default: Page }>([
  "../../../app/**/page.tsx",
  "../../../app/**/layout.tsx",
]);
// One that waits for its own data on the server can't be rendered here.
const pages = Object.keys(sources).filter(
  (path) => !/export default async /.test(sources[path]),
);
// Read without waiting, as `use` does with one it has seen before.
const params = Object.assign(Promise.resolve({}), {
  status: "fulfilled",
  value: {},
});

it.each(pages)("%s comes to rest with reduced motion", async (path) => {
  const { default: Page } = await modules[path]();
  const { container } = await loadWithReducedMotion(
    <Page params={params} searchParams={params} />,
  );
  await vi.waitFor(() => expect(notAtRest(container)).toEqual([]));
});
