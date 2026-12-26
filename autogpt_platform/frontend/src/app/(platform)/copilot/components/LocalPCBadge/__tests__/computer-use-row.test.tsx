import {
  getGetExperimentalGetSessionExecutorMockHandler200,
  getPostExperimentalSetSessionComputerUseConsentMockHandler200,
} from "@/app/api/__generated__/endpoints/copilot/copilot.msw";
import type { ComputerUseStands } from "@/app/api/__generated__/models/computerUseStands";
import type { ExecutorStatus } from "@/app/api/__generated__/models/executorStatus";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { useState } from "react";
import { beforeEach, expect, test } from "vitest";
import { LocalPCComputerUseConsent } from "../../LocalPCComputerUseConsent/LocalPCComputerUseConsent";
import { LocalPCBadge } from "../LocalPCBadge";

const SESSION_ID = "11111111-1111-4111-8111-111111111111";
const CONSENT_URL =
  "http://localhost:3000/api/proxy/api/copilot/sessions/:sessionId/executor/consent";

const NOTHING_ASKS = "This chat is Unsupervised, so nothing in it asks.";

const CONNECTED: ExecutorStatus = {
  kind: "shim",
  platform: "windows",
  machine_id: "machine-1",
  computer_use_consent: "approved",
  computer_use_driver: "cua-driver 0.38.0",
  computer_use_tools: ["click", "get_window_state"],
};

function serve(stands: ComputerUseStands | null, status = CONNECTED) {
  server.use(
    getGetExperimentalGetSessionExecutorMockHandler200({
      ...status,
      computer_use_stands: stands,
    }),
  );
}

// The chat's header, as the page puts its two parts together.
function Header({ expertName }: { expertName?: string }) {
  const [isReopened, setIsReopened] = useState(false);
  return (
    <>
      <LocalPCBadge
        sessionID={SESSION_ID}
        expertName={expertName}
        onAllowComputerUse={() => setIsReopened(true)}
      />
      <LocalPCComputerUseConsent
        sessionID={SESSION_ID}
        isReopened={isReopened}
        onReopenedDone={() => setIsReopened(false)}
      />
      <Toaster />
    </>
  );
}

async function openDetails(expertName?: string) {
  const user = userEvent.setup();
  render(<Header expertName={expertName} />);
  await user.click(
    await screen.findByRole("button", {
      name: /^local pc (connected|disconnected)/i,
    }),
  );
  return user;
}

beforeEach(() => {
  server.use(
    getGetFeatureFlagsMockHandler({
      flags: { [Flag.LOCAL_PC_EXECUTOR]: true },
      configured: true,
    }),
  );
});

test.each<[ComputerUseStands, string]>([
  [{ how: "asks" }, "Maya asks first."],
  [
    { how: "asks", can_stop: true },
    "Maya asks first, except for actions you allowed before.",
  ],
  [{ how: "allowed", scope: "chat", can_stop: true }, "Allowed in this chat."],
  [
    { how: "allowed", scope: "expert", can_stop: true },
    "Allowed in every chat with Maya on this computer.",
  ],
  [
    { how: "allowed", scope: "team", can_stop: true },
    "Allowed in every chat on this computer.",
  ],
  [
    { how: "judged", scope: "chat", can_stop: true },
    "Otto decides when to ask, in this chat.",
  ],
  [
    { how: "judged", scope: "expert", can_stop: true },
    "Otto decides when to ask, in every chat with Maya on this computer.",
  ],
  // In an Unsupervised chat, where there is nothing to stop.
  [{ how: "judged", scope: "chat" }, "Otto decides when to ask, in this chat."],
  [{ how: "unsupervised" }, "This chat is Unsupervised, so Maya doesn't ask."],
])("says how computer use goes: %o", async (stands, line) => {
  serve(stands);

  await openDetails("Maya");

  expect(await screen.findByText(line)).toBeDefined();
  expect(screen.queryByRole("button", { name: "Stop allowing" }) !== null).toBe(
    !!stands.can_stop,
  );
  expect(screen.queryByRole("button", { name: "Allow…" })).toBeNull();
});

test("calls Otto by his name in his own chats", async () => {
  serve({ how: "allowed", scope: "expert", can_stop: true });

  await openDetails();

  expect(
    await screen.findByText(
      "Allowed in every chat with Otto on this computer.",
    ),
  ).toBeDefined();
});

test("says nothing where the computer offers no computer use", async () => {
  serve(null);

  await openDetails();

  expect(await screen.findByText(/files and commands route/i)).toBeDefined();
  expect(screen.queryByText("Computer use")).toBeNull();
});

test("stops it, and says that a running action finishes first", async () => {
  const stopped: string[] = [];
  serve({ how: "allowed", scope: "expert", can_stop: true });
  server.use(
    http.delete(CONSENT_URL, ({ params }) => {
      stopped.push(String(params.sessionId));
      serve({ how: "asks" });
      return new HttpResponse(null, { status: 204 });
    }),
  );
  const user = await openDetails();

  await user.click(
    await screen.findByRole("button", { name: "Stop allowing" }),
  );

  const line = await screen.findByText("Otto asks first.");
  expect(stopped).toEqual([SESSION_ID]);
  expect(
    await screen.findByText(
      "An action that is already running finishes first.",
    ),
  ).toBeDefined();
  expect(screen.queryByRole("button", { name: "Stop allowing" })).toBeNull();
  // The button took the focus with it; the line that says so has it now.
  expect(line.parentElement).toBe(document.activeElement);
});

test("stops it while the computer is off", async () => {
  serve(
    { how: "allowed", scope: "chat", can_stop: true },
    { kind: "none", computer_use_consent: "pending" },
  );
  server.use(
    http.delete(CONSENT_URL, () => {
      serve(null, { kind: "none", computer_use_consent: "pending" });
      return new HttpResponse(null, { status: 204 });
    }),
  );
  const user = await openDetails();

  await user.click(
    await screen.findByRole("button", { name: "Stop allowing" }),
  );

  await waitFor(() => expect(screen.queryByText("Computer use")).toBeNull());
});

test("says that it is still allowed when it could not be stopped", async () => {
  serve({ how: "allowed", scope: "chat", can_stop: true });
  server.use(
    http.delete(CONSENT_URL, () => new HttpResponse(null, { status: 503 })),
  );
  const user = await openDetails();

  await user.click(
    await screen.findByRole("button", { name: "Stop allowing" }),
  );

  expect(
    await screen.findByText("It is still allowed. Try again."),
  ).toBeDefined();
  expect(screen.getByText("Allowed in this chat.")).toBeDefined();
  expect(screen.getByRole("button", { name: "Stop allowing" })).toBeDefined();
});

test("says why there is nothing to stop, and reads again what stands", async () => {
  serve({ how: "allowed", scope: "chat", can_stop: true });
  server.use(
    http.delete(CONSENT_URL, () => {
      serve({ how: "unsupervised" });
      return HttpResponse.json({ detail: NOTHING_ASKS }, { status: 409 });
    }),
  );
  const user = await openDetails();

  await user.click(
    await screen.findByRole("button", { name: "Stop allowing" }),
  );

  expect(
    await screen.findByText("This chat is Unsupervised, so Otto doesn't ask."),
  ).toBeDefined();
  expect(await screen.findByText(NOTHING_ASKS)).toBeDefined();
  expect(screen.queryByText(/try again/i)).toBeNull();
  expect(screen.queryByRole("button", { name: "Stop allowing" })).toBeNull();
});

test("after a no to the pop-up, opens it again to allow", async () => {
  serve({ how: "refused" }, { ...CONNECTED, computer_use_consent: "denied" });
  server.use(
    getPostExperimentalSetSessionComputerUseConsentMockHandler200(() => {
      serve({ how: "allowed", scope: "chat", can_stop: true });
      return { computer_use_consent: "approved" };
    }),
  );
  const user = await openDetails();
  expect(await screen.findByText("Not allowed in this chat.")).toBeDefined();
  expect(screen.queryByRole("dialog", { name: /requesting/i })).toBeNull();

  await user.click(screen.getByRole("button", { name: "Allow…" }));
  await user.click(
    await screen.findByRole("button", { name: "Allow for this session" }),
  );

  await waitFor(() =>
    expect(
      screen.queryByRole("button", { name: "Allow for this session" }),
    ).toBeNull(),
  );
  await user.click(
    screen.getByRole("button", { name: /^local pc connected/i }),
  );
  expect(await screen.findByText("Allowed in this chat.")).toBeDefined();

  // Stopped once more, it does not open by itself.
  server.use(
    http.delete(CONSENT_URL, () => {
      serve(
        { how: "refused" },
        { ...CONNECTED, computer_use_consent: "denied" },
      );
      return new HttpResponse(null, { status: 204 });
    }),
  );
  await user.click(screen.getByRole("button", { name: "Stop allowing" }));
  expect(await screen.findByText("Not allowed in this chat.")).toBeDefined();
  expect(
    screen.queryByRole("button", { name: "Allow for this session" }),
  ).toBeNull();
});

test("a second no to the pop-up closes it and is not sent again", async () => {
  let answers = 0;
  serve({ how: "refused" }, { ...CONNECTED, computer_use_consent: "denied" });
  server.use(
    getPostExperimentalSetSessionComputerUseConsentMockHandler200(() => {
      answers += 1;
      return { computer_use_consent: "denied" };
    }),
  );
  const user = await openDetails();
  await user.click(await screen.findByRole("button", { name: "Allow…" }));

  await user.click(
    await screen.findByRole("button", { name: "Not this time" }),
  );

  await waitFor(() =>
    expect(screen.queryByRole("button", { name: "Not this time" })).toBeNull(),
  );
  expect(answers).toBe(0);
});

test("a no to the pop-up is sent where the one before no longer counts", async () => {
  const answers: unknown[] = [];
  const later = { ...CONNECTED, computer_use_tools: ["click"] };
  serve({ how: "refused" }, { ...CONNECTED, computer_use_consent: "denied" });
  server.use(
    http.post(CONSENT_URL, async ({ request }) => {
      const { approved } = (await request.json()) as { approved: boolean };
      answers.push(approved);
      const state = approved ? "pending" : "denied";
      serve({ how: "asks" }, { ...later, computer_use_consent: state });
      return approved
        ? HttpResponse.json({ detail: "The scope changed" }, { status: 409 })
        : HttpResponse.json({ computer_use_consent: state });
    }),
  );
  const user = await openDetails();
  await user.click(await screen.findByRole("button", { name: "Allow…" }));
  await user.click(
    await screen.findByRole("button", { name: "Allow for this session" }),
  );
  await waitFor(() => expect(answers).toEqual([true]));

  const refuse = screen.getByRole("button", { name: "Not this time" });
  await waitFor(() => expect(refuse).toHaveProperty("disabled", false));
  await user.click(refuse);

  await waitFor(() =>
    expect(screen.queryByRole("button", { name: "Not this time" })).toBeNull(),
  );
  expect(answers).toEqual([true, false]);
});

test("closed while a yes is being saved, it stays until that is done", async () => {
  let refuse = () => {};
  const refused = new Promise<void>((resolve) => (refuse = resolve));
  serve({ how: "refused" }, { ...CONNECTED, computer_use_consent: "denied" });
  server.use(
    http.post(CONSENT_URL, async () => {
      await refused;
      return HttpResponse.json({ detail: "Try later" }, { status: 503 });
    }),
  );
  const user = await openDetails();
  await user.click(await screen.findByRole("button", { name: "Allow…" }));
  await user.click(
    await screen.findByRole("button", { name: "Allow for this session" }),
  );

  try {
    await user.click(screen.getByRole("button", { name: "Close" }));
    expect(screen.getByRole("dialog", { name: /requesting/i })).toBeDefined();
  } finally {
    refuse();
  }

  const allow = await screen.findByRole("button", {
    name: "Allow for this session",
  });
  await waitFor(() => expect(allow).toHaveProperty("disabled", false));
});
