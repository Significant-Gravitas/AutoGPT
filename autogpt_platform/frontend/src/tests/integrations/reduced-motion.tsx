import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render } from "@testing-library/react";
import { MotionConfig, MotionGlobalConfig } from "framer-motion";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { renderToString } from "react-dom/server";
import { expect, onTestFinished, vi } from "vitest";

import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { BackendAPIProvider } from "@/lib/autogpt-server-api/context";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { ProActivationProvider } from "@/services/pro-activation/ProActivationProvider";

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

/**
 * `piece` as the server sends it, which can't know that somebody asked for less
 * motion, and then taken over by a browser that does. `isReduced` is what the
 * test file's mock of `useReducedMotion` answers, and `sent` what the server left
 * hidden, blurred or moved.
 *
 * The browser has to keep what was sent: drawn again there, a piece would start
 * at rest and show nothing. Both run in the same made-up window, so a difference
 * that only a missing `window` makes isn't seen.
 */
export function loadWithReducedMotion(
  piece: ReactNode,
  isReduced: { current: boolean },
) {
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
                <ProActivationProvider>
                  <SidebarProvider>{piece}</SidebarProvider>
                </ProActivationProvider>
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
  const sent = notAtRest(container);

  isReduced.current = true;
  // Every entrance jumps to its end, so nothing waits for one.
  MotionGlobalConfig.skipAnimations = true;
  onTestFinished(() => {
    MotionGlobalConfig.skipAnimations = false;
  });
  const hydrationErrors: string[] = [];
  render(ui, {
    container,
    hydrate: true,
    onRecoverableError: (error, { componentStack }) =>
      hydrationErrors.push(`${error}${componentStack ?? ""}`),
  });
  expect(hydrationErrors).toEqual([]);

  async function expectToRest() {
    await vi.waitFor(() => expect(notAtRest(container)).toEqual([]), {
      timeout: 5_000,
    });
    // A part that loads later can differ too.
    await act(async () => {});
    expect(hydrationErrors).toEqual([]);
  }

  return { sent, container, expectToRest };
}
