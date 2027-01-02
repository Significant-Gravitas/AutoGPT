import type { Expert } from "@/app/api/__generated__/models/expert";
import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { getGetExpertQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import { server } from "@/mocks/mock-server";
import {
  forgetKeptSouls,
  getSoul,
  soulKey,
} from "@/services/experts/kept-souls";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { FormEvent, ReactNode } from "react";
import { beforeEach, expect, onTestFinished, test, vi } from "vitest";
import { useSoulDrawer } from "./useSoulDrawer";

const { toast } = vi.hoisted(() => ({ toast: vi.fn() }));
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast,
  useToast: () => ({ toast }),
}));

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
  return { ...hook, onClose, queryClient };
}

/** Answers a save only when told to. */
function holdSave(status: number) {
  let answer = () => {};
  const isHeld = new Promise<void>((resolve) => {
    answer = resolve;
  });
  const isAsked = new Promise<void>((resolve) => {
    server.use(
      http.patch("*/api/experts/maria/soul", async ({ request }) => {
        const soul = (await request.json()) as ExpertSoulUpdate;
        resolve();
        await isHeld;
        return HttpResponse.json({ ...MARIA, ...soul }, { status });
      }),
    );
  });
  return { isAsked, answer };
}

function getMessages() {
  return toast.mock.calls.map(([{ title, description }]) => [
    title,
    description,
  ]);
}

beforeEach(() => {
  forgetKeptSouls();
  server.use(http.get("*/api/experts/maria", () => HttpResponse.json(MARIA)));
  toast.mockClear();
});

test.each([
  {
    name: "closes the panel once it is saved",
    status: 200,
    isClosedFirst: false,
    closes: 1,
    says: ["Soul saved", undefined],
  },
  {
    // Another Soul may be open by then, whose edits would be lost.
    name: "closes nothing when its panel was closed before that",
    status: 200,
    isClosedFirst: true,
    closes: 0,
    says: ["Soul saved", undefined],
  },
  {
    name: "keeps the edits when they can't be saved",
    status: 500,
    isClosedFirst: false,
    closes: 0,
    says: [
      "Couldn't save Soul",
      "Your edits are still here. Please try again.",
    ],
  },
  {
    name: "says where the edits wait when the panel was closed before that",
    status: 500,
    isClosedFirst: true,
    closes: 0,
    says: [
      "Couldn't save Soul",
      "Your changes weren't saved. Open Maria's Soul to try again.",
    ],
  },
])("$name", async ({ status, isClosedFirst, closes, says }) => {
  const { isAsked, answer } = holdSave(status);
  const { result, unmount, onClose } = renderSoul();
  act(() => result.current.updateField("voice_preferences", "Crisp."));
  let saving = Promise.resolve();
  act(() => {
    saving = result.current.save(SUBMIT);
  });
  await isAsked;
  if (isClosedFirst) unmount();
  answer();
  await act(() => saving);

  expect(getMessages()).toEqual([says]);
  expect(onClose).toHaveBeenCalledTimes(closes);
});

test("isn't undone by a read that was sent before the save", async () => {
  let arrive = () => {};
  const isHeld = new Promise<void>((resolve) => {
    arrive = resolve;
  });
  // Also after a failed check, so that nothing stays open.
  onTestFinished(() => arrive());
  let reads = 0;
  server.use(
    http.get("*/api/experts/maria", async () => {
      reads += 1;
      if (reads > 1) {
        return HttpResponse.json({ ...MARIA, voice_preferences: "Crisp." });
      }
      await isHeld;
      return HttpResponse.json({ ...MARIA, voice_preferences: "" });
    }),
  );
  const { isAsked, answer } = holdSave(200);
  const { result, queryClient } = renderSoul();
  const held = { queryKey: getGetExpertQueryKey("maria") };
  expect(queryClient.isFetching(held)).toBe(1);
  act(() => result.current.updateField("voice_preferences", "Crisp."));
  let saving = Promise.resolve();
  act(() => {
    saving = result.current.save(SUBMIT);
  });
  await isAsked;
  act(() => result.current.updateField("voice_preferences", "Friendly."));
  answer();
  // Only once the save is known: a read that lands before it changes nothing.
  await waitFor(() =>
    expect(getSoul(soulKey(null, "maria")).sent).toHaveLength(0),
  );
  arrive();
  await act(() => saving);
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));

  expect(reads).toBe(2);
  expect(result.current.soul.voice_preferences).toBe("Friendly.");
  // Nobody else has saved anything.
  expect(result.current.changedName).toBeNull();
});

test.each([
  ["saved", 200, "Soul saved", undefined],
  [
    "couldn't be saved",
    500,
    "Couldn't save Soul",
    "Your edits are still here. Please try again.",
  ],
])(
  "stays open with what was typed meanwhile when it %s",
  async (_, status, title, description) => {
    const { isAsked, answer } = holdSave(status);
    const { result, onClose } = renderSoul();
    act(() => result.current.updateField("voice_preferences", "Crisp."));
    let saving = Promise.resolve();
    act(() => {
      saving = result.current.save(SUBMIT);
    });
    await isAsked;
    act(() => result.current.updateField("voice_preferences", "Friendly."));
    answer();
    await act(() => saving);

    expect(getMessages()).toEqual([[title, description]]);
    expect(onClose).not.toHaveBeenCalled();
    expect(result.current.soul.voice_preferences).toBe("Friendly.");
    // It can be saved in turn.
    await waitFor(() =>
      expect(result.current).toMatchObject({ isPending: false, canSave: true }),
    );
  },
);
