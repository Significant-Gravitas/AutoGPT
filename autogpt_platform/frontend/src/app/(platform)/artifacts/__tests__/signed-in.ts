import { readServerSession } from "@/lib/auth/server/getServerSession";
import { vi } from "vitest";

// The Files page asks for a sign-in (PROTECTED_PAGES). Without a session, the
// app's start-up check sends the browser to log in, and the URL these tests
// drive would become the log-in page's.
export function signIn() {
  vi.mocked(readServerSession).mockResolvedValue({
    user: { id: "user-1", email: "person@example.com" },
  } as Awaited<ReturnType<typeof readServerSession>>);
}
