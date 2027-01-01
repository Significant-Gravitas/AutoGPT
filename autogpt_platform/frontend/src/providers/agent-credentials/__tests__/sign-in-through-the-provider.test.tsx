import { http, HttpResponse } from "msw";
import { useContext, useState } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import CredentialsProvider, {
  CredentialsActionsContext,
  CredentialsProvidersContext,
} from "../credentials-provider";

const { said, onFail } = vi.hoisted(() => {
  const said = vi.fn();
  // The same each time: the provider reads the list again for a new one.
  return { said, onFail: () => said };
});

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: said,
  useToastOnFail: () => onFail,
}));

const MADE = { id: "made", provider: "google", type: "oauth2", title: "Made" };

function SignIn() {
  const providers = useContext(CredentialsProvidersContext);
  const google = providers?.google;
  const actions = useContext(CredentialsActionsContext);
  const [outcome, setOutcome] = useState("waiting");
  if (!google) return null;
  return (
    <>
      <button
        onClick={() =>
          google.oAuthCallback("a-code", "a-state").then(
            ({ id }) => setOutcome(`connected ${id}`),
            () => setOutcome("failed"),
          )
        }
      >
        Sign in
      </button>
      <button onClick={() => void google.deleteCredentials(MADE.id)}>
        Delete it
      </button>
      <button onClick={() => actions?.reload()}>Read again</button>
      <p>{outcome}</p>
      <p>{google.savedCredentials.map(({ title }) => title).join()}</p>
    </>
  );
}

beforeEach(() => {
  said.mockClear();
  signInAs(GRACE);
  serveTeam();
  server.use(
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json([{ name: "google", description: "Google" }]),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
  );
});
afterEach(signOut);

async function signIn() {
  render(
    <CredentialsProvider>
      <SignIn />
    </CredentialsProvider>,
  );
  fireEvent.click(await screen.findByRole("button", { name: "Sign in" }));
}

it("leaves saying what went wrong to whoever asked", async () => {
  server.use(
    http.post("*/api/integrations/google/callback", () =>
      HttpResponse.json({ detail: "Not this one." }, { status: 400 }),
    ),
  );
  await signIn();
  expect(await screen.findByText("failed")).toBeDefined();
  expect(said).not.toHaveBeenCalled();
});

it("is connected also where the list can't be read after it", async () => {
  server.use(
    http.post("*/api/integrations/google/callback", () => {
      server.use(
        http.get("*/api/integrations/credentials", () =>
          HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
      );
      return HttpResponse.json(MADE);
    }),
  );
  await signIn();
  expect(await screen.findByText("connected made")).toBeDefined();
  expect(await screen.findByText("Made")).toBeDefined();
});

it("doesn't bring back what was deleted while the list was on its way", async () => {
  let fail = () => {};
  const held = new Promise<void>((resolve) => {
    fail = resolve;
  });
  const deleted: unknown[] = [];
  server.use(
    http.get("*/api/integrations/credentials", () => HttpResponse.json([MADE])),
    http.post("*/api/integrations/google/callback", () => {
      server.use(
        http.get("*/api/integrations/credentials", async () => {
          await held;
          return HttpResponse.json({ detail: "Down" }, { status: 400 });
        }),
      );
      return HttpResponse.json(MADE);
    }),
    http.delete("*/api/integrations/google/credentials/:id", ({ params }) => {
      deleted.push(params.id);
      return HttpResponse.json({ deleted: true, revoked: true });
    }),
  );
  await signIn();
  try {
    expect(await screen.findByText("Made")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Delete it" }));
    await waitFor(() => expect(screen.queryByText("Made")).toBeNull());
    expect(deleted).toEqual([MADE.id]);
  } finally {
    fail();
  }
  expect(await screen.findByText("connected made")).toBeDefined();
  expect(screen.queryByText("Made")).toBeNull();
});

it("leaves it to the next list whether a connection made then stays", async () => {
  let isDown = true;
  server.use(
    http.post("*/api/integrations/google/callback", () => {
      server.use(
        http.get("*/api/integrations/credentials", () =>
          isDown
            ? HttpResponse.json({ detail: "Down" }, { status: 400 })
            : HttpResponse.json([]),
        ),
      );
      return HttpResponse.json(MADE);
    }),
  );
  await signIn();
  expect(await screen.findByText("Made")).toBeDefined();
  isDown = false;
  fireEvent.click(screen.getByRole("button", { name: "Read again" }));
  await waitFor(() => expect(screen.queryByText("Made")).toBeNull());
});

it("doesn't bring back what a later list no longer has", async () => {
  let fail = () => {};
  const held = new Promise<void>((resolve) => {
    fail = resolve;
  });
  let asked = 0;
  server.use(
    http.get("*/api/integrations/credentials", () => HttpResponse.json([MADE])),
    http.post("*/api/integrations/google/callback", () => {
      server.use(
        http.get("*/api/integrations/credentials", async () => {
          asked += 1;
          // Removed in the settings meanwhile.
          if (asked > 1) return HttpResponse.json([]);
          await held;
          return HttpResponse.json({ detail: "Down" }, { status: 400 });
        }),
      );
      return HttpResponse.json(MADE);
    }),
  );
  await signIn();
  try {
    await waitFor(() => expect(asked).toBe(1));
    fireEvent.click(screen.getByRole("button", { name: "Read again" }));
    await waitFor(() => expect(screen.queryByText("Made")).toBeNull());
  } finally {
    fail();
  }
  expect(await screen.findByText("connected made")).toBeDefined();
  expect(screen.queryByText("Made")).toBeNull();
});
