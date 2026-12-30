import { server } from "@/mocks/mock-server";
import { screen, within } from "@/tests/integrations/test-utils";
import { fireEvent } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { expect } from "vitest";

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
};

/** Answers the page's reads: the waiting setups, and no account with access. */
export function waiting(setups: () => (typeof SETUP)[]) {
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
  organizations?: (typeof ORGANIZATION)[];
}

/** Answers the check of an address; the requests' addresses land in the
 * returned list. */
export function accounts(...known: Account[]) {
  const checked: string[] = [];
  server.use(
    http.get("*/api/auth/admin/list-users", ({ request }) => {
      const email = new URL(request.url).searchParams.get("filterValue") ?? "";
      checked.push(email);
      const users = known
        .filter((account) => account.email === email)
        .map((account) => ({
          id: account.id ?? "user-1",
          email,
          name: "",
          image: null,
          role: "user",
          emailVerified: account.emailVerified ?? true,
          createdAt: "2025-03-04T10:00:00Z",
          banned: account.banned ?? false,
        }));
      return HttpResponse.json({ users, total: users.length });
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
