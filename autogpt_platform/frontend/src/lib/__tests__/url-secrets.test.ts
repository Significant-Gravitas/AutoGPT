import { describe, expect, it } from "vitest";
import { REDACTED } from "../sentry-url-redaction";
import { redactURLSecrets } from "../url-secrets";

const ENCODED = encodeURIComponent(REDACTED);

describe("redactURLSecrets", () => {
  it.each([
    // A reset link, and the GET a reset form sends before the page hydrates.
    [
      "https://platform.agpt.co/reset-password?token=r3s3t",
      `https://platform.agpt.co/reset-password?token=${REDACTED}`,
    ],
    [
      "/reset-password?password=hunter2hunter2&confirmPassword=hunter2hunter2",
      `/reset-password?password=${REDACTED}&confirmPassword=${REDACTED}`,
    ],
    [
      "/reset-password?email=someone%40example.com",
      `/reset-password?email=${REDACTED}`,
    ],
    [
      "/signup?email=a@b.co&newPassword=x&next=%2Fhome",
      `/signup?email=${REDACTED}&newPassword=${REDACTED}&next=%2Fhome`,
    ],
    // Email verification and an OAuth return.
    [
      "/api/auth/verify-email?token=eyJ.a.b&callbackURL=%2Fauth%2Fcallback",
      `/api/auth/verify-email?token=${REDACTED}&callbackURL=%2Fauth%2Fcallback`,
    ],
    [
      "/auth/integrations/setup-wizard?code=c0de&state=st4te&provider=github",
      `/auth/integrations/setup-wizard?code=${REDACTED}&state=${REDACTED}&provider=github`,
    ],
    // A fragment, as a browser keeps it in the page's own URL.
    [
      "/auth/callback#access_token=a.b&type=recovery",
      `/auth/callback#access_token=${REDACTED}&type=recovery`,
    ],
    // Any case, and credential-shaped names.
    ["/x?Token=a&ID_TOKEN=b", `/x?Token=${REDACTED}&ID_TOKEN=${REDACTED}`],
    [
      "https://storage.example.com/f.png?X-Amz-Signature=abc&X-Amz-Date=1",
      `https://storage.example.com/f.png?X-Amz-Signature=${REDACTED}&X-Amz-Date=1`,
    ],
    // An address under any name.
    ["/admin/users?user=ops%40example.com", `/admin/users?user=${REDACTED}`],
    // A URL inside another's parameter, as a redirect carries it, encoded
    // or not.
    [
      "/login?next=%2Freset-password%3Ftoken%3Dr3s3t%26tab%3D1",
      `/login?next=%2Freset-password%3Ftoken%3D${ENCODED}%26tab%3D1`,
    ],
    [
      "/login?next=/reset-password?token=r3s3t&tab=1",
      `/login?next=/reset-password?token=${REDACTED}&tab=1`,
    ],
    // HTML-escaped, as an element's attributes are recorded.
    [
      'a:attr__href="/reset-password?tab=1&amp;token=r3s3t"nth-child="1"',
      `a:attr__href="/reset-password?tab=1&amp;token=${REDACTED}"nth-child="1"`,
    ],
    // Pages and routes whose own path is the credential, quoted too.
    ["/link/t-1?platform=discord", `/link/${REDACTED}?platform=discord`],
    [
      'a:attr__href="/share/chat/s-1"nth-child="2"',
      `a:attr__href="/share/chat/${REDACTED}"nth-child="2"`,
    ],
    ["https://h/share/chat/s-1", `https://h/share/chat/${REDACTED}`],
    [
      "https://h/api/auth/reset-password/r3s3t?callbackURL=https%3A%2F%2Fh%2Freset-password",
      `https://h/api/auth/reset-password/${REDACTED}?callbackURL=https%3A%2F%2Fh%2Freset-password`,
    ],
  ])("masks %s", (text, expected) => {
    expect(redactURLSecrets(text)).toBe(expected);
  });

  it.each([
    "https://platform.agpt.co/library?sort=updated&folder=f-1",
    "/marketplace/search?searchTerm=email+writer&page=2",
    "/home?sessionId=s-1&utm_source=newsletter",
    "/login?email_verification=expired",
    "/reset-password?error=link_expired&error_code=otp_expired",
    "/auth/authorize?client_id=c&code_challenge=x&code_challenge_method=S256",
    // An empty value holds nothing; an already masked one stays as it is.
    "/reset-password?email=",
    `/reset-password?token=${REDACTED}`,
    // Not URLs.
    "someone@example.com",
    "Use code=ABC at checkout",
    "/link/[token]",
    'a:attr__href="/link/slack"nth-child="1"',
  ])("keeps %s", (text) => {
    expect(redactURLSecrets(text)).toBe(text);
  });
});
