import { describe, expect, it } from "vitest";
import { REDACTED } from "../credential-paths";
import { redactURLSecrets } from "../url-secrets";

const ENCODED = encodeURIComponent(REDACTED);
// posthog-js cuts every string property to this length.
const LONGEST_PROPERTY = 65_535;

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
      "/cb?hash=h&jwt=a.b.c&ticket=t&nonce=n&client_assertion=x&code_verifier=v",
      `/cb?hash=${REDACTED}&jwt=${REDACTED}&ticket=${REDACTED}&nonce=${REDACTED}&client_assertion=${REDACTED}&code_verifier=${REDACTED}`,
    ],
    // A secret's value goes whole, a ";" or "?" in it included, and a ";" or
    // "?" starts a parameter however many came before it.
    ["/x?token=a;b?c=d&page=2", `/x?token=${REDACTED}&page=2`],
    [
      "/x?a=1;b=2;c=3;d=4;e=5;f=6;g=7;h=8?token=t",
      `/x?a=1;b=2;c=3;d=4;e=5;f=6;g=7;h=8?token=${REDACTED}`,
    ],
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
    // A name encoded once more inside it.
    [
      "/login?next=%2Freset-password%3F%74oken%3Dr-1",
      `/login?next=%2Freset-password%3Ftoken%3D${ENCODED}`,
    ],
    // A credential path inside it: the setup link's own redirect to sign-in
    // (link/[token]/helpers.ts), Telegram's signed login included, a share,
    // and one encoded twice.
    [
      `/login?next=${encodeURIComponent("/link/l1nk-t0k3n?id=7&auth_date=1&hash=h4sh")}`,
      `/login?next=${encodeURIComponent(`/link/${REDACTED}?id=7&auth_date=1&hash=${REDACTED}`)}`,
    ],
    ["/login?next=%2Fshare%2Fs-1", `/login?next=%2Fshare%2F${ENCODED}`],
    [
      "/signup?next=https%3A%2F%2Fplatform.agpt.co%2Fshare%2Fchat%2Fs-1",
      `/signup?next=https%3A%2F%2Fplatform.agpt.co%2Fshare%2Fchat%2F${ENCODED}`,
    ],
    [
      "/login?next=%252Flink%252Fl1nk",
      `/login?next=${encodeURIComponent(`%2Flink%2F${ENCODED}`)}`,
    ],
    // Three redirects deep, each keeping its own encoding.
    [
      `/login?next=${encodeURIComponent(`/auth/authorize?redirect_uri=${encodeURIComponent(`https://app.example.com/cb?next=${encodeURIComponent("/x?state=st4te&tab=1")}`)}`)}`,
      `/login?next=${encodeURIComponent(`/auth/authorize?redirect_uri=${encodeURIComponent(`https://app.example.com/cb?next=${encodeURIComponent(`/x?state=${REDACTED}&tab=1`)}`)}`)}`,
    ],
    // Deeper than any redirect the app builds: masked whole.
    [`/login?next=${encodedTimes(8, "/x?token=t")}`, `/login?next=${REDACTED}`],
    // A stray "%" or a broken UTF-8 sequence hides nothing around it.
    [
      "/login?next=%2Freset-password%3Ftoken%3Dr3s3t%",
      `/login?next=%2Freset-password%3Ftoken%3D${ENCODED}`,
    ],
    [
      "/login?next=%2Fx%E0%A4%3Ftoken%3Dr3s3t",
      `/login?next=${encodeURIComponent(`/x%E0%A4?token=${REDACTED}`)}`,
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
    // A redirect to a page that holds nothing secret.
    "/login?next=%2Fhome",
    "/login?next=%2Flibrary%3Fsort%3Dupdated%26folder%3Df-1",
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

// Every string of every event goes through it on the page's main thread, and
// a link can be crafted, so each check is one pass, however long the value.
describe("redactURLSecrets on a crafted value", () => {
  it.each([
    ["with no address", `?q=${"a".repeat(LONGEST_PROPERTY)}`],
    ["ending at an @", `?q=${"a.".repeat(LONGEST_PROPERTY / 2)}@`],
    ["of many @s with no domain", `?q=${`x@${"a".repeat(62)}.`.repeat(1_000)}`],
    ["whose name never meets its =", `?${"a".repeat(LONGEST_PROPERTY)}`],
    ["after a quote", `"${"a".repeat(LONGEST_PROPERTY)}`],
    ["of many parameters", `#${"x=1;".repeat(LONGEST_PROPERTY / 4)}`],
    [
      "holding URLs within URLs",
      `?next=${encodeURIComponent(`/x?next=${encodeURIComponent(`/y?q=${"b".repeat(60_000)}`)}`)}`,
    ],
  ])("masks one %s in well under 50 ms", (_, text) => {
    expect(fastestOfThree(() => redactURLSecrets(text))).toBeLessThan(50);
  });
});

function encodedTimes(times: number, text: string) {
  let encoded = text;
  for (let time = 0; time < times; time++) {
    encoded = encodeURIComponent(encoded);
  }
  return encoded;
}

// The fastest of three runs, so a garbage collection mid-run can't fail it.
function fastestOfThree(run: () => void) {
  let fastest = Infinity;
  for (let attempt = 0; attempt < 3; attempt++) {
    const started = performance.now();
    run();
    fastest = Math.min(fastest, performance.now() - started);
  }
  return fastest;
}
