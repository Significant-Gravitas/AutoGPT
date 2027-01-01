import { server } from "@/mocks/mock-server";
import { screen, within } from "@/tests/integrations/test-utils";
import { fireEvent } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, expect } from "vitest";

// No request of these pages has anybody's address in its own: every test that
// imports this file checks it.
const withAddress: string[] = [];
server.events.on("request:start", ({ request }) => {
  const url = decodeURIComponent(request.url);
  if (url.includes("@")) withAddress.push(url);
});
afterEach(() => expect(withAddress.splice(0)).toEqual([]));

export const EMAIL = "nicholas@acme.test";
export const SETUPS = "*/api/admin/org-customer-setups";

export const SETUP = {
  id: "setup-1",
  email: EMAIL,
  state: "no_account",
  tier: "BUSINESS" as string | null,
  seats: 15,
  // Last day Jun 30, 2027: the plan stops when Jul 1 begins (UTC).
  ends_at: "2027-07-01T00:00:00Z" as string | null,
  note: "Annual plan" as string | null,
  about: null as string | null,
  credits: 250_000 as number | null,
  credit_reference: "INV-1042" as string | null,
  organization_id: null as string | null,
  organization_name: "Acme" as string | null,
  gave_access: false,
  created_at: "2026-12-23T10:00:00Z",
};

/** What a save that leaves the setup as it is sends. */
export const UNCHANGED = {
  tier: "BUSINESS",
  seats: 15,
  ends_at: "2027-07-01T00:00:00.000Z",
  note: "Annual plan",
  about: null,
  credits: 250_000,
  credit_reference: "INV-1042",
  organization_id: null,
  organization_name: "Acme",
  confirmed_account_id: null,
};

export const ACCOUNT = {
  id: "user-1",
  created_at: "2025-03-04T10:00:00Z",
  sign_in_methods: ["credential"],
  last_signed_in_at: "2025-08-09T09:00:00Z" as string | null,
};

export const ORGANIZATION = {
  org_id: "org-acme",
  name: "Acme",
  slug: "acme",
  owner_user_id: "user-1",
  owner_email: EMAIL,
  plan: null as Record<string, unknown> | null,
  members: 1,
  pending_invitations: 0,
  seats_in_use: 1,
  balance: 250_000,
  access_enabled: true,
  from_setup: true,
};

const LISTED = {
  org_id: "org-acme",
  name: "Acme",
  owner_user_id: "user-1",
  owner_email: "nicholas@acme.test",
  tier: "BUSINESS",
  seats: 15,
  seats_in_use: 14,
  ends_at: "2027-07-01T00:00:00Z" as string | null,
  full_access_until: null as string | null,
  state: "active",
  access_enabled: true,
};

/** A customer as the server lists one. */
export function listed(name: string, more: Partial<typeof LISTED> = {}) {
  const id = name.toLowerCase().replaceAll(" ", "-");
  return {
    ...LISTED,
    org_id: `org-${id}`,
    name,
    owner_email: `owner@${id}.test`,
    ...more,
  };
}

type Listed = ReturnType<typeof listed>;

/** Answers the list of customers as the server does; what was asked for lands
 * in the returned list. */
export function customers(all: () => Listed[]) {
  const asked: Record<string, unknown>[] = [];
  server.use(
    http.post("*/api/admin/org-plans/search", async ({ request }) => {
      const ask = (await request.json()) as {
        name_or_email?: string;
        states?: string[];
        latest_first?: boolean;
        page?: number;
        page_size?: number;
      };
      asked.push(ask);
      const { states = [], page = 1, page_size: size = 25 } = ask;
      const part = (ask.name_or_email ?? "").toLowerCase();
      const found = all().filter(({ name, owner_email: owner }) =>
        `${name} ${owner}`.toLowerCase().includes(part),
      );
      const plans = found
        .filter(({ state }) => !states.length || states.includes(state))
        .sort((one, other) => {
          if (!one.ends_at || !other.ends_at) {
            return Number(!one.ends_at) - Number(!other.ends_at);
          }
          const days = Date.parse(one.ends_at) - Date.parse(other.ends_at);
          return ask.latest_first ? -days : days;
        });
      const counts: Record<string, number> = {};
      found.forEach(({ state }) => {
        counts[state] = (counts[state] ?? 0) + 1;
      });
      return HttpResponse.json({
        plans: plans.slice((page - 1) * size, page * size),
        counts,
        total: plans.length,
        page,
        page_size: size,
      });
    }),
  );
  return asked;
}

/** Answers the page's reads: the waiting setups, no account with access, and
 * no customer until *customers* says so. */
export function waiting(setups: () => (typeof SETUP)[]) {
  customers(() => []);
  server.use(
    http.get("*/api/admin/org-access", () =>
      HttpResponse.json({ grants: [], total: 0, page: 1, page_size: 25 }),
    ),
    http.get(SETUPS, ({ request }) => {
      const params = new URL(request.url).searchParams;
      const page = Number(params.get("page"));
      const size = Number(params.get("page_size"));
      const all = setups();
      return HttpResponse.json({
        setups: all.slice((page - 1) * size, page * size),
        total: all.length,
        page,
        page_size: size,
      });
    }),
  );
}

interface Account {
  email: string;
  id?: string;
  emailVerified?: boolean;
  banned?: boolean;
  closed?: boolean;
  organizations?: (typeof ORGANIZATION)[];
}

/** Answers the check of an address; the requests' addresses land in the
 * returned list. */
export function accounts(...known: Account[]) {
  const checked: string[] = [];
  server.use(
    http.post(`${SETUPS}/check-address`, async ({ request }) => {
      const { email } = (await request.json()) as { email: string };
      checked.push(email);
      const account = known.find((one) => one.email === email);
      return HttpResponse.json({
        account: account
          ? {
              id: account.id ?? "user-1",
              name: null,
              created_at: "2025-03-04T10:00:00Z",
              sign_in_methods: ["credential"],
              last_signed_in_at: null,
              is_verified: account.emailVerified ?? true,
              is_banned: account.banned ?? false,
              is_closed: account.closed ?? false,
              has_access: false,
              organizations: [],
            }
          : null,
        waiting_setup_id: null,
      });
    }),
    http.get("*/api/auth/admin/get-user", ({ request }) => {
      const id = new URL(request.url).searchParams.get("id");
      const account = known.find((one) => (one.id ?? "user-1") === id);
      return account
        ? HttpResponse.json({
            id,
            email: account.email,
            name: "",
            emailVerified: account.emailVerified ?? true,
            createdAt: "2025-03-04T10:00:00Z",
          })
        : HttpResponse.json({ message: "No" }, { status: 404 });
    }),
    http.get("*/api/admin/org-plans/orgs", ({ request }) => {
      const id = new URL(request.url).searchParams.get("user_id");
      const account = known.find((one) => (one.id ?? "user-1") === id);
      return HttpResponse.json(account?.organizations ?? []);
    }),
  );
  return checked;
}

/** Records what is sent, and gives each request the next answer; the last one
 * goes on answering. */
export function answers(...given: { body?: unknown; status?: number }[]) {
  const sent: Record<string, unknown>[] = [];
  async function handler({ request }: { request: Request }) {
    const answer = given[Math.min(sent.length, given.length - 1)];
    const text = await request.text();
    sent.push(text ? JSON.parse(text) : {});
    if (answer.status === 0) return HttpResponse.error();
    if (answer.status === 204) return new HttpResponse(null, { status: 204 });
    return HttpResponse.json(answer.body as Record<string, unknown>, {
      status: answer.status ?? 200,
    });
  }
  return { sent, handler };
}

// The label of a setup with no name goes on with its address.
function findOpen(name: string) {
  return screen.findByRole("button", {
    name: (label) => label.split(", ")[0] === `Open ${name}`,
  });
}

export async function findRow(name: string) {
  const open = await findOpen(name);
  return within(open.closest("li") as HTMLElement);
}

export async function openRecord(name: string) {
  fireEvent.click(await findOpen(name));
  return within(await screen.findByRole("dialog", { name }));
}

export async function findDialog(name: string | RegExp) {
  return within(await screen.findByRole("dialog", { name }));
}

export function type(
  scope: ReturnType<typeof within>,
  label: string,
  value: string,
) {
  fireEvent.change(
    scope.getByLabelText(label, { selector: "input, textarea" }),
    { target: { value } },
  );
}

export function press(scope: ReturnType<typeof within>, name: string) {
  fireEvent.click(scope.getByRole("button", { name }));
}

/** Stands in for the toast: hands on what it shows, once it is sure that
 * recordings leave it out, as it can name a customer's address. */
export function expectPrivate(show: (notice: object) => void) {
  return ({ isPrivate, ...notice }: { isPrivate?: boolean }) => {
    expect(isPrivate).toBe(true);
    show(notice);
  };
}
