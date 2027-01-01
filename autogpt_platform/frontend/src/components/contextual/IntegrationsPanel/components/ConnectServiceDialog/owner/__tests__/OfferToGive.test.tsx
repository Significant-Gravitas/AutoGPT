import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { ORG_ID } from "@/app/(platform)/teams/__tests__/fixtures";
import {
  NADIA,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { render, screen } from "@/tests/integrations/test-utils";

import { OfferToGive } from "../OfferToGive";

const DESIGN = {
  kind: "team" as const,
  id: "team-design",
  name: "Design",
  memberCount: 3,
};

beforeEach(() => signInAs(NADIA));
afterEach(signOut);

it.each([
  ["the service", "google", null, "google"],
  ["its entry in our catalog", "mcp", "mcp_linear", "mcp_linear"],
])(
  "signs in again at %s, in place of giving the one they have",
  async (_, provider, mcp_catalog_entry, entry) => {
    serveTeam();
    const close = vi.fn();
    const onSignInInstead = vi.fn();
    render(
      <OfferToGive
        offer={{
          giving: {
            orgID: ORG_ID,
            owner: DESIGN,
            credential: {
              id: "mine",
              provider,
              service: provider,
              type: "oauth2",
              title: NADIA.email,
              username: NADIA.email,
              scopes: null,
              host: null,
              mcp_catalog_entry,
            },
          },
          openings: 1,
          isOpen: true,
          close,
        }}
        onSignInInstead={onSignInInstead}
      />,
    );
    await userEvent.click(
      await screen.findByRole("link", {
        name: "Sign in with an account made for the team",
      }),
    );
    expect(close).toHaveBeenCalled();
    expect(onSignInInstead).toHaveBeenCalledWith(entry, DESIGN);
  },
);
