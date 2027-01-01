import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig, MotionGlobalConfig } from "framer-motion";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { act, type ReactNode } from "react";
import { hydrateRoot } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { expect, it, onTestFinished, vi } from "vitest";

import FilesPage from "@/app/(platform)/artifacts/page";
import { APIKeyListSkeleton } from "@/app/(platform)/settings/api-keys/components/APIKeyListSkeleton/APIKeyListSkeleton";
import SettingsLayout from "@/app/(platform)/settings/layout";
import TourPage from "@/app/(public)/tour/chat/page";
import { FadeIn } from "@/components/atoms/FadeIn/FadeIn";
import { RevealItem } from "@/components/atoms/Reveal/Reveal";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { AppSidebar } from "@/components/layout/AppSidebar/AppSidebar";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { BackendAPIProvider } from "@/lib/autogpt-server-api/context";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";

// The server can't know that somebody asked for less motion, so its HTML holds
// the start of every entrance. The browser knows from its first render on.
const isReduced = vi.hoisted(() => ({ current: false }));
vi.mock("framer-motion", async (importOriginal) => ({
  ...(await importOriginal<typeof import("framer-motion")>()),
  useReducedMotion: () => isReduced.current,
}));

function numbersIn(text: string) {
  return (text.match(/-?\d*\.?\d+/g) ?? []).map(Number);
}

/** Fully there, sharp, and neither moved nor scaled. */
function isAtRest({ opacity, filter, transform }: CSSStyleDeclaration) {
  return (
    (opacity === "" || Number(opacity) === 1) &&
    numbersIn(filter).every((blur) => blur === 0) &&
    [...transform.matchAll(/(\w+)\(([^)]*)\)/g)].every(([, name, values]) =>
      numbersIn(values).every(
        (value) => value === (name.startsWith("scale") ? 1 : 0),
      ),
    )
  );
}

function notAtRest(container: Element) {
  return [...container.querySelectorAll<HTMLElement>("[style]")]
    .filter(({ style }) => !isAtRest(style))
    .map((element) => element.getAttribute("style"));
}

it.each([
  ["the sidebar", <AppSidebar key="it" />],
  ["the tour", <TourPage key="it" />],
  ["Files", <FilesPage key="it" />],
  ["the settings' navigation", <SettingsLayout key="it">Hello</SettingsLayout>],
  ["a loading list of API keys", <APIKeyListSkeleton key="it" />],
  ["Reveal", <RevealItem key="it">Hello</RevealItem>],
  [
    "Reveal without its blur",
    <RevealItem key="it" blur={false}>
      Hello
    </RevealItem>,
  ],
  ["FadeIn", <FadeIn key="it">Hello</FadeIn>],
])("%s comes to rest with reduced motion", async (_, piece) => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  onTestFinished(() => queryClient.clear());
  const ui = (
    <MotionConfig reducedMotion="user">
      <QueryClientProvider client={queryClient}>
        <NuqsTestingAdapter>
          <BackendAPIProvider>
            <OnboardingProvider>
              <TooltipProvider>
                <SidebarProvider>{piece}</SidebarProvider>
              </TooltipProvider>
            </OnboardingProvider>
          </BackendAPIProvider>
        </NuqsTestingAdapter>
      </QueryClientProvider>
    </MotionConfig>
  );
  const container = document.createElement("div");
  document.body.append(container);
  onTestFinished(() => container.remove());

  isReduced.current = false;
  container.innerHTML = renderToString(ui);
  expect(notAtRest(container)).not.toEqual([]);

  isReduced.current = true;
  // Every entrance jumps to its end, so nothing here waits for one.
  MotionGlobalConfig.skipAnimations = true;
  onTestFinished(() => {
    MotionGlobalConfig.skipAnimations = false;
  });
  const root = await act(async () => hydrateRoot(container, ui));
  onTestFinished(() => act(async () => root.unmount()));
  await vi.waitFor(() => expect(notAtRest(container)).toEqual([]), {
    timeout: 5_000,
  });
});
