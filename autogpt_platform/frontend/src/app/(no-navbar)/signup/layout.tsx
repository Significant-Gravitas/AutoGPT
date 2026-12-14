import { SessionCookieProvider } from "@/components/auth/SessionCookieProvider";
import { hasSessionCookie } from "@/lib/auth/server/hasSessionCookie";
import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { alternates: { canonical: "/signup" } };

export default async function SignupLayout({
  children,
}: {
  children: ReactNode;
}) {
  return (
    <SessionCookieProvider hasSessionCookie={await hasSessionCookie()}>
      {children}
    </SessionCookieProvider>
  );
}
