import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, test, vi } from "vitest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import { act, render, screen, within } from "@/tests/integrations/test-utils";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "../../CopilotPendingReviews/CopilotPendingReviews";
import { CHAT_SESSION, referenceCard } from "./fixtures";

function renderCard(review: PendingHumanReviewModel) {
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json([review]),
    ),
  );
  render(
    <CopilotChatActionsProvider onSend={vi.fn()} onBackendTurn={vi.fn()}>
      <CopilotPendingReviews
        organizationId={null}
        teamId={null}
        chatSessionId={CHAT_SESSION}
      />
    </CopilotChatActionsProvider>,
  );
}

async function card() {
  return within(await screen.findByRole("article"));
}

test("a held delete names its folder in the headline, not as a raw id", async () => {
  renderCard(referenceCard("Delete folder"));

  const view = await card();
  expect(
    view.getByRole("heading", { name: /Delete a library folder Q3 reports/ }),
  ).toBeDefined();
  expect(view.queryByText("f-q3")).toBeNull();
  const folder = view.getByRole("link", { name: "Q3 reports" });
  expect(folder.getAttribute("href")).toBe("/library?folder=f-q3");
});

test("a list of ids reads as linked names, one that resolved to nothing counted, never shown", async () => {
  renderCard(referenceCard("Move agents"));

  const view = await card();
  const digest = view.getByRole("link", { name: "Morning digest" });
  expect(digest.getAttribute("href")).toBe("/library/agents/lib-digest");
  expect(view.queryByText(/lib-gone/)).toBeNull();
  expect(view.getByText(/\+3 more/)).toBeDefined();
});

test("an id nothing resolved is never shown", async () => {
  renderCard(referenceCard("Unresolved id"));

  const view = await card();
  expect(view.getByRole("heading", { name: "Delete a preset" })).toBeDefined();
  expect(view.queryByText(/3f0c9a2e-preset-gone/)).toBeNull();
  expect(view.queryAllByRole("link")).toHaveLength(0);
});

test("a row written before the allowlist keeps every argument it stored", async () => {
  const review = referenceCard("Unresolved id");
  const payload = review.payload as Record<string, unknown>;
  delete payload.shown;
  payload.fields = [{ key: "preset_id", label: "Preset", format: null }];
  renderCard(review);

  const view = await card();
  expect(view.getByText("3f0c9a2e-preset-gone")).toBeDefined();
});

test("a stored link that leaves the app is dropped, the name kept", async () => {
  const review = referenceCard("Message chat");
  const payload = review.payload as { references: { href: string }[] };
  payload.references[0].href = "https://evil.example/phish";
  renderCard(review);

  const view = await card();
  expect(view.getByText("Q3 planning", { selector: "span" })).toBeDefined();
  expect(view.queryAllByRole("link")).toHaveLength(0);
});

test("hovering a resolved link shows its kind, description, facts and ID", async () => {
  renderCard(referenceCard("Move agents"));

  const view = await card();
  await userEvent.hover(view.getByRole("link", { name: "Morning digest" }));

  const tip = within(await screen.findByRole("tooltip"));
  expect(tip.getByText("Workflow")).toBeDefined();
  expect(tip.getByText("Morning digest")).toBeDefined();
  expect(
    tip.getByText("Summarises overnight email and news at 7am."),
  ).toBeDefined();
  expect(
    tip.getByText(/^Version 3 · In Mornings · Last run .+ ago$/),
  ).toBeDefined();
  expect(tip.getByText("lib-digest")).toBeDefined();
});

test("a schedule's card words its cadence and next run for a person", async () => {
  renderCard(referenceCard("Pause schedule"));

  const view = await card();
  await userEvent.hover(view.getByRole("link", { name: "Daily digest" }));

  const tip = await screen.findByRole("tooltip");
  expect(tip.textContent).toContain("Every day at");
  expect(tip.textContent).toMatch(/Next run (in .+|.+ ago)/);
  expect(tip.textContent).not.toContain("0 7 * * *");
});

test("a chat's card says how long ago it was last active", async () => {
  renderCard(referenceCard("Message chat"));

  const view = await card();
  await userEvent.hover(view.getByRole("link", { name: "Q3 planning" }));

  const tip = await screen.findByRole("tooltip");
  expect(tip.textContent).toMatch(/Last active .+ ago/);
  expect(tip.textContent).not.toContain("2026-09-24");
});

test("a hire's card lists its template's skills, as the marketplace card does", async () => {
  renderCard(referenceCard("Confirm team change"));

  const view = await card();
  await userEvent.hover(view.getByText("Grace"));

  const tip = within(await screen.findByRole("tooltip"));
  expect(
    tip.getByText("Release notes, Changelog, Incident review +1 more"),
  ).toBeDefined();
});

test("a card with nothing but its kind shows only the kind, title and ID", async () => {
  renderCard(referenceCard("Remove workflow"));

  const view = await card();
  await userEvent.hover(view.getByRole("link", { name: "Receipt matcher" }));

  const tip = await screen.findByRole("tooltip");
  const lines = [...tip.querySelectorAll("p")].map((p) => p.textContent);
  expect(lines).toEqual(["Expert workflow", "Receipt matcher", "wf-receipts"]);
});

// A fact with neither text nor a readable time has nothing to show.
const EMPTY_FACTS = [
  { text: "", cron: null, label: null, at: null },
  { text: "", cron: null, label: "Last run", at: "not a date" },
];

function withFacts(story: string, meta: object[]) {
  const review = referenceCard(story);
  const payload = review.payload as { references: { meta: object[] }[] };
  payload.references[0].meta = meta;
  return review;
}

test("a card whose facts have nothing to show has no facts line", async () => {
  renderCard(withFacts("Remove workflow", EMPTY_FACTS));

  const view = await card();
  await userEvent.hover(view.getByRole("link", { name: "Receipt matcher" }));

  const tip = await screen.findByRole("tooltip");
  const lines = [...tip.querySelectorAll("p")].map((p) => p.textContent);
  expect(lines).toEqual(["Expert workflow", "Receipt matcher", "wf-receipts"]);
});

test("a card's facts line skips the facts with nothing to show, separators and all", async () => {
  renderCard(
    withFacts("Remove workflow", [
      EMPTY_FACTS[0],
      { text: "Version 3", cron: null, label: null, at: null },
      EMPTY_FACTS[1],
      { text: "In Finance", cron: null, label: null, at: null },
    ]),
  );

  const view = await card();
  await userEvent.hover(view.getByRole("link", { name: "Receipt matcher" }));

  const tip = await screen.findByRole("tooltip");
  expect(
    tip.querySelector('[data-slot="reference-card-facts"]')?.textContent,
  ).toBe("Version 3 · In Finance");
});

test("a held team change names who joins, never its one-time id", async () => {
  renderCard(referenceCard("Confirm team change"));

  const view = await card();
  expect(
    view.getByRole("heading", { name: /Confirm the team change.*Grace/ }),
  ).toBeDefined();
  expect(view.queryByText("cf-1")).toBeNull();
});

test("a named thing with no page still shows its card, unlinked", async () => {
  renderCard(referenceCard("Confirm team change"));

  const view = await card();
  expect(view.queryAllByRole("link")).toHaveLength(0);
  await userEvent.hover(view.getByText("Grace"));

  const tip = within(await screen.findByRole("tooltip"));
  expect(tip.getByText("New hire")).toBeDefined();
  expect(tip.getByText("Ships on Thursdays.")).toBeDefined();
});

test("an unlinked name's card opens from the keyboard too", async () => {
  renderCard(referenceCard("Confirm team change"));

  const view = await card();
  const grace = view.getByText("Grace");
  expect(grace.getAttribute("tabindex")).toBe("0");
  act(() => grace.focus());

  const tip = within(await screen.findByRole("tooltip"));
  expect(tip.getByText("New hire")).toBeDefined();
});

test("a link with no card has no tooltip, only the ID as its title", async () => {
  const review = referenceCard("Move agents");
  const payload = review.payload as {
    references: { kind: unknown; summary: unknown }[];
  };
  payload.references.forEach((ref) => {
    ref.kind = null;
    ref.summary = null;
  });
  renderCard(review);

  const view = await card();
  const digest = view.getByRole("link", { name: "Morning digest" });
  await userEvent.hover(digest);

  expect(digest.getAttribute("title")).toBe("lib-digest");
  await new Promise((resolve) => setTimeout(resolve, 400));
  expect(screen.queryByRole("tooltip")).toBeNull();
});

test("a list the server clipped still counts every ID it held", async () => {
  const review = referenceCard("Move agents");
  const payload = review.payload as {
    arguments: Record<string, unknown>;
    clipped: string[];
    reference_totals: Record<string, number>;
  };
  payload.arguments.agent_ids = '["lib-digest", "lib-gone", "lib-tri…';
  payload.clipped = ["agent_ids"];
  payload.reference_totals.agent_ids = 120;
  renderCard(review);

  const view = await card();
  expect(view.getByRole("link", { name: "Morning digest" })).toBeDefined();
  // Four of the five it looked up have names; the rest are counted.
  expect(view.getByText(/\+116 more/)).toBeDefined();
});

test("agent IDs that resolved to nothing are left out beside a resolved folder headline", async () => {
  const review = referenceCard("Move agents");
  const payload = review.payload as {
    arguments: Record<string, unknown>;
    references: { key: string; name: string | null; href: string | null }[];
    reference_totals: Record<string, number>;
  };
  payload.arguments.agent_ids = ["lib-lost-1", "lib-lost-2"];
  payload.references = [
    payload.references.find((ref) => ref.key === "folder_id")!,
    ...["lib-lost-1", "lib-lost-2"].map((id) => ({
      key: "agent_ids",
      entity: "library_agent",
      id,
      name: null,
      href: null,
      summary: null,
    })),
  ];
  payload.reference_totals = { folder_id: 1, agent_ids: 2 };
  renderCard(review);

  const view = await card();
  expect(
    view.getByRole("heading", {
      name: /Move workflows into a library folder Archive/,
    }),
  ).toBeDefined();
  expect(view.queryByText(/lib-lost/)).toBeNull();
});

test.each([
  ["Follow-up in two days", "Runs in", "2 days 3 hours", "183420"],
  ["Weekly follow-up", "Repeats", "Every Monday at 09:00", "0 9 * * 1"],
])(
  "%s: the argument reads as its schema labels and words it",
  async (story, label, text, raw) => {
    renderCard(referenceCard(story));

    const view = await card();
    expect(view.getByText(label)).toBeDefined();
    expect(view.getByText(text)).toBeDefined();
    expect(view.queryByText(raw)).toBeNull();
  },
);

test("Delegate and wait: the card names the Expert, never the wait or the prompt", async () => {
  renderCard(referenceCard("Delegate and wait"));

  const article = await screen.findByRole("article");
  expect(
    within(article).getByRole("heading", { name: /Give a task to Ada/ }),
  ).toBeDefined();
  expect(article.textContent).not.toMatch(/Waits up to|3 minutes|dossiers/);
});

test("a schedule its words cannot name is left out, never shown raw", async () => {
  const review = referenceCard("Weekly follow-up");
  (review.payload as { arguments: Record<string, unknown> }).arguments.cron =
    "*/7 9-17 * * 1-5";
  renderCard(review);

  const article = await screen.findByRole("article");
  expect(article.textContent).not.toMatch(/\*\/7|Cron Expression|Repeats/);
});
