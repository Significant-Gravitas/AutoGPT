import type { Expert } from "@/app/api/__generated__/models/expert";
import { server } from "@/mocks/mock-server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { FormEvent, ReactNode } from "react";
import { expect, test, vi } from "vitest";
import { useSoulDrawer } from "./useSoulDrawer";

const MARIA = {
  id: "maria",
  name: "Maria",
  identity: "You find pages that should rank.",
  voice_preferences: "",
  boundaries: "",
} as Expert;

const SUBMIT = {
  preventDefault: () => {},
} as FormEvent<HTMLFormElement>;

function renderSoul() {
  const onClose = vi.fn();
  const queryClient = new QueryClient();
  const hook = renderHook(() => useSoulDrawer({ expert: MARIA, onClose }), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    ),
  });
  return { ...hook, onClose };
}

test.each([
  ["closes the panel once it is saved", false, 1],
  // Another Soul may be open by then, whose edits would be lost.
  ["closes nothing when its panel was closed before that", true, 0],
])("%s", async (_, isClosedFirst, times) => {
  let answer = () => {};
  const isAsked = new Promise<void>((asked) => {
    server.use(
      http.patch("*/api/experts/maria/soul", async () => {
        asked();
        await new Promise<void>((resolve) => {
          answer = resolve;
        });
        return HttpResponse.json(MARIA);
      }),
    );
  });
  const { result, unmount, onClose } = renderSoul();
  let saving = Promise.resolve();
  act(() => {
    saving = result.current.save(SUBMIT);
  });
  await isAsked;
  if (isClosedFirst) unmount();
  answer();
  await act(() => saving);
  expect(onClose).toHaveBeenCalledTimes(times);
});
