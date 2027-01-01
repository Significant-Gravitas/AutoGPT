import { http, HttpResponse } from "msw";
import { useContext, useState } from "react";
import { afterEach, beforeEach, expect, it } from "vitest";

import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";

import CredentialsProvider, {
  CredentialsProvidersContext,
} from "../credentials-provider";

const MADE = { id: "made", provider: "google", type: "oauth2", title: "Made" };

function SignIn() {
  const providers = useContext(CredentialsProvidersContext);
  const google = providers?.google;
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
      <p>{outcome}</p>
      <p>{google.savedCredentials.map(({ title }) => title).join()}</p>
    </>
  );
}

beforeEach(() => {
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
      <Toaster />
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
  // A message is drawn a moment after it was sent.
  await expect(
    screen.findByText(/Unable to/, undefined, { timeout: 500 }),
  ).rejects.toThrow();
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
