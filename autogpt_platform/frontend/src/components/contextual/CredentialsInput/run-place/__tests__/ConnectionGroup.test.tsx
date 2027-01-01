import { expect, it, vi } from "vitest";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { render, screen } from "@/tests/integrations/test-utils";

import { ConnectionGroup } from "../ConnectionGroup";

const FINANCE = {
  orgID: "org-acme",
  orgName: "Acme",
  orgAvatarUrl: null,
  team: { id: "team-finance", name: "Finance" },
  isUnread: false,
  ownOnly: null,
  readSharedAgain: () => Promise.resolve([]),
};

it.each([
  ["a sign-in", "oauth2", null, true],
  ["a key pasted for an MCP server", "oauth2", "bearer", false],
  ["a name and a password for one", "oauth2", "basic", false],
  ["a key", "api_key", null, false],
] as const)(
  "says that everyone acts as one account only of a sign-in: %s",
  async (_, type, mcp_auth_scheme, isSaid) => {
    render(
      <DropdownMenu open>
        <DropdownMenuTrigger>Open</DropdownMenuTrigger>
        <DropdownMenuContent>
          <ConnectionGroup
            whose="team"
            place={FINANCE}
            provider="mcp"
            serviceName="Tools"
            connections={[
              {
                id: "mcp-1",
                title: "tools.test",
                type,
                mcp_auth_scheme,
                owner_type: "TEAM",
              },
            ]}
            chosenID={undefined}
            short={null}
            onSelect={vi.fn()}
          />
        </DropdownMenuContent>
      </DropdownMenu>,
    );
    expect(await screen.findByText("tools.test")).toBeDefined();
    expect(
      screen.queryByText("Everyone in Finance acts as this account") !== null,
    ).toBe(isSaid);
  },
);

it("doesn't call a connection of the team's that has no name yours", async () => {
  render(
    <DropdownMenu open>
      <DropdownMenuTrigger>Open</DropdownMenuTrigger>
      <DropdownMenuContent>
        <ConnectionGroup
          whose="team"
          place={FINANCE}
          provider="stripe"
          serviceName="Stripe"
          connections={[
            {
              id: "stripe-1",
              title: undefined,
              username: undefined,
              type: "api_key",
              owner_type: "TEAM",
            },
          ]}
          chosenID={undefined}
          short={null}
          onSelect={vi.fn()}
        />
      </DropdownMenuContent>
    </DropdownMenu>,
  );
  expect(
    await screen.findByRole("menuitem", { name: "Stripe account" }),
  ).toBeDefined();
});
