import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createElement, type ReactNode } from "react";
import { expect, it, vi } from "vitest";

import { getGetV1ListProvidersMockHandler200 } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { server } from "@/mocks/mock-server";

import { useConnectServiceDialog } from "../useConnectServiceDialog";

const DESIGN = {
  kind: "team" as const,
  id: "team-design",
  name: "Design",
  memberCount: 3,
};

function withQueries({ children }: { children: ReactNode }) {
  return createElement(
    QueryClientProvider,
    {
      client: new QueryClient({
        defaultOptions: { queries: { retry: false } },
      }),
    },
    children,
  );
}

it.each([
  ["is open already", true],
  ["is closed", false],
])(
  "signs in to the service that was asked for when it %s",
  async (_, isOpen) => {
    server.use(
      getGetV1ListProvidersMockHandler200([
        {
          name: "google",
          description: "Mail",
          supported_auth_types: ["oauth2"],
        },
      ] as never),
    );
    const onOpenChange = vi.fn();
    const { result, rerender } = renderHook(
      ({ open }) => useConnectServiceDialog({ open, onOpenChange }),
      { wrapper: withQueries, initialProps: { open: isOpen } },
    );
    act(() => result.current.handleSignInInstead("google", DESIGN));
    expect(onOpenChange.mock.calls).toEqual(isOpen ? [] : [[true]]);
    rerender({ open: true });
    await waitFor(() =>
      expect(result.current.selectedProvider?.id).toBe("google"),
    );
    expect(result.current.owner).toEqual(DESIGN);
  },
);
