import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  AppRouterContext,
  type AppRouterInstance,
} from "next/dist/shared/lib/app-router-context.shared-runtime";
import {
  PathnameContext,
  SearchParamsContext,
} from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsAdapter } from "nuqs/adapters/react";
import LibraryPage from "@/app/(platform)/library/page";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { BackendAPIProvider } from "@/lib/autogpt-server-api/context";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import "@/app/globals.css";

const router: AppRouterInstance = {
  back() {},
  forward() {},
  refresh() {},
  push() {},
  replace() {},
  prefetch() {},
};

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: false } },
});

// Signed out of any organization, as the integration tests render the page.
useOrgTeamStore.setState({ isLoaded: true });

createRoot(document.getElementById("root")!).render(
  <AppRouterContext.Provider value={router}>
    <PathnameContext.Provider value="/library">
      <SearchParamsContext.Provider value={new URLSearchParams()}>
        <QueryClientProvider client={queryClient}>
          <NuqsAdapter>
            <BackendAPIProvider>
              <OnboardingProvider>
                <TooltipProvider>
                  {/* The app shell's header on phones: pt-6, the 36px sidebar
                      button, pb-4 (PlatformChrome.tsx). */}
                  <header className="flex px-6 pt-6 pb-4">
                    <button
                      type="button"
                      aria-label="Toggle Sidebar"
                      className="size-9"
                    />
                  </header>
                  <LibraryPage />
                </TooltipProvider>
              </OnboardingProvider>
            </BackendAPIProvider>
          </NuqsAdapter>
        </QueryClientProvider>
      </SearchParamsContext.Provider>
    </PathnameContext.Provider>
  </AppRouterContext.Provider>,
);
