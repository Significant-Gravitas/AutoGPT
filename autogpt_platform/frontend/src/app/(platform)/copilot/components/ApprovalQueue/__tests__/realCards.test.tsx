import { http, HttpResponse } from "msw";
import { expect, test, vi } from "vitest";
import { isIdKey } from "@/components/organisms/ApprovalFields/helpers";
import { server } from "@/mocks/mock-server";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "../../CopilotPendingReviews/CopilotPendingReviews";
import { realCardSchemaHandler, realCards, CHAT_SESSION } from "./fixtures";

const cards = realCards();

test.each(cards.map((card) => [card.story, card] as const))(
  "the real %s card names its subject and labels every input in plain words",
  async (_, card) => {
    server.use(
      http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
        HttpResponse.json([card.review]),
      ),
      realCardSchemaHandler(cards),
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

    const payload = card.review.payload as {
      headline: { ask: string; object: string | null };
      fields: { key: string; label: string }[];
      preview: { covers: string[] } | null;
    };
    const { ask, object } = payload.headline;
    const heading = [ask, object].join(" ").trim();
    expect(
      await screen.findByRole("heading", {
        name: (name) => name.includes(heading),
      }),
    ).toBeDefined();
    const card_ = screen.getByRole("region", { name: "Waiting for you" });
    const text = card_.textContent ?? "";
    expect(text).not.toMatch(
      /[a-z][A-Z]\w*Input|ProgrammingLanguage|Literal\[/,
    );
    expect(text).not.toContain("sk-live");
    // Nested values too: a secret reads as hidden, a camelCase key in words.
    expect(text).not.toContain("[redacted]");
    expect(text).not.toContain("mimeType");
    expect(text).not.toContain("MimeType");
    if (card.schema) {
      // Labels come from the schema once it arrives; each shown input has one.
      // An argument the preview shows by name is not listed again.
      const covered = payload.preview?.covers ?? [];
      const shown = payload.fields.find(
        (field) => !isIdKey(field.key) && !covered.includes(field.key),
      );
      if (shown) await screen.findByText(shown.label);
    }
  },
);

test("a code block's step renders as code", async () => {
  const card = cards.find((c) => c.story === "Execute Code Step")!;
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json([card.review]),
    ),
    realCardSchemaHandler(cards),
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
  const code = await screen.findByText(/import pandas as pd/);
  expect(code.closest("pre")).not.toBeNull();
});

test("a held command reads as its text, not as a JSON string", async () => {
  const card = cards.find((c) => c.story === "Sandbox Command")!;
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json([card.review]),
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
  const command = (card.review.payload as { arguments: { command: string } })
    .arguments.command;
  const code = (await screen.findByText(/post2-hooks-that-convert/)).closest(
    "pre",
  )!;
  expect(command.length).toBeGreaterThan(20_000);
  expect(code.textContent).toBe(command);
  expect(code.textContent).toContain("'EOF'\n# How to Write");
  expect(code.textContent).toContain(
    '"Your posts get likes but no customers."',
  );
  expect(code.textContent).not.toContain("\\n");
});

test("a long body opens whole, in a box that scrolls", async () => {
  const card = cards.find((c) => c.story === "Gmail Newsletter")!;
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json([card.review]),
    ),
    realCardSchemaHandler(cards),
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
  const body = (card.review.payload as { arguments: { body: string } })
    .arguments.body;
  const showAll = await screen.findByRole("button", { name: /Show all/ });
  // Folded, the formatted newsletter is cut to three lines by height.
  const content = document.querySelector(
    "[data-slot=field-value-long-text-content]",
  )!;
  expect(content.className).toContain("max-h-[3lh]");
  expect(content.className).toContain("overflow-hidden");
  fireEvent.click(showAll);
  // The newsletter is markdown, so it reads formatted; none of it is cut.
  const formatted = document.querySelector(
    "[data-slot=field-value-markdown]",
  ) as HTMLElement;
  expect(formatted).not.toBeNull();
  expect(formatted.textContent).not.toContain("## ");
  expect(formatted.textContent).not.toContain("**");
  expect(formatted.querySelectorAll("li").length).toBe(
    (body.match(/^- /gm) ?? []).length,
  );
  expect(formatted.textContent).toContain("Three edits that turn a lecture");
  const box = formatted.closest("[data-slot=field-value-long-text-body]")!;
  expect(box.className).toContain("overflow-y-auto");
});

test("a browser card names the site and says each thing it does there", async () => {
  const card = cards.find((c) => c.story === "Browser Form")!;
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json([card.review]),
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

  expect(
    await screen.findByRole("heading", {
      name: "On www.renfe.com, do 3 things, among them: click Pagar 43,20 €",
    }),
  ).toBeDefined();
  const lines = [
    "You didn't ask for this, so Otto is asking first.",
    "Type \u201cDana Ruiz\u201d into \u201cNombre y apellidos\u201d.",
    "Choose \u201cBásico\u201d in \u201cTarifa\u201d.",
    "Click \u201cPagar 43,20 €\u201d.",
  ];
  for (const line of lines) expect(screen.getByText(line)).toBeDefined();
  // The numbers that the page has for them say nothing to a person.
  const shown = screen.getByRole("region", { name: "Waiting for you" });
  expect(shown.textContent).not.toMatch(/\be12\b|s-41|Ref scope/i);
});

test("a card the check opens says why, quotes its note and names what runs", async () => {
  const card = cards.find((c) => c.story === "Checked Command")!;
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json([card.review]),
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

  const lines = [
    "You didn't ask for this, so Otto is asking first.",
    "The check's note: \u201cPublishes the site, though only a preview was asked for.\u201d",
    "It runs code from “/home/user/app/deploy.sh”, which the check read.",
  ];
  for (const line of lines) expect(await screen.findByText(line)).toBeDefined();
  expect(screen.queryByText(/Not sure this is safe/)).toBeNull();
});
