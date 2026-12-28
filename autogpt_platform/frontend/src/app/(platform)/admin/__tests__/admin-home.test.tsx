import { getAccountMenuItems } from "@/components/layout/Navbar/helpers";
import { getServerSession } from "@/lib/auth/server/getServerSession";
import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, expect, it, vi } from "vitest";
import AdminDashboardPage from "../dashboard/page";
import AdminIndexPage from "../page";
import AdminSettingsPage from "../settings/page";

const HOME = "/admin/users";
const redirectMock = vi.hoisted(() =>
  vi.fn((to: string): never => {
    throw new Error(`sent to ${to}`);
  }),
);

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  redirect: redirectMock,
}));

afterEach(() => {
  redirectMock.mockClear();
});

function signedInAs(role: string) {
  vi.mocked(getServerSession).mockResolvedValue({
    session: { id: "session-1", token: "token-1" },
    user: {
      id: "user-1",
      email: "visitor@example.com",
      name: "Visitor",
      role,
      createdAt: new Date(0),
    },
  } as never);
}

async function open(page: () => Promise<ReactNode>) {
  return renderToStaticMarkup(await page());
}

const PAGES = [
  ["/admin", AdminIndexPage],
  ["/admin/settings", AdminSettingsPage],
  ["/admin/dashboard", AdminDashboardPage],
] as const;

it.each(PAGES)("%s takes an admin to Users", async (_route, page) => {
  signedInAs("admin");

  await expect(open(page)).rejects.toThrow(`sent to ${HOME}`);
  expect(redirectMock).toHaveBeenCalledTimes(1);
});

it.each(PAGES)("%s doesn't take a member there", async (_route, page) => {
  signedInAs("user");

  await expect(open(page)).rejects.toThrow("sent to /unauthorized");
  expect(redirectMock).toHaveBeenCalledTimes(1);
});

it("opens Users from Admin in the account menu", () => {
  const admin = getAccountMenuItems("admin")
    .flatMap((group) => group.items)
    .find((item) => item.text === "Admin");

  expect(admin?.href).toBe(HOME);
});
