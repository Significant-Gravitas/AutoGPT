import {
  CRAFTED_INPUT_LIMIT_MS,
  CRAFTED_INPUT_TEST_TIMEOUT_MS,
  fastestTryMs,
} from "@/tests/integrations/crafted-input-time";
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
    // A secret word as part of a name.
    [
      "/cb?auth_code=a&otpCode=b&access_key=c&session_id=d&oauth_verifier=e",
      `/cb?auth_code=${REDACTED}&otpCode=${REDACTED}&access_key=${REDACTED}&session_id=${REDACTED}&oauth_verifier=${REDACTED}`,
    ],
    [
      "/home?sessionId=s-1&utm_source=newsletter",
      `/home?sessionId=${REDACTED}&utm_source=newsletter`,
    ],
    // A secret's value goes whole, a ";" or "?" in it included, and a ";" or
    // "?" starts a parameter however many came before it.
    ["/x?token=a;b?c=d&page=2", `/x?token=${REDACTED}&page=2`],
    // A quote is part of a value: a URL a browser writes out encodes it.
    ["/x?token=ab'cd&page=2", `/x?token=${REDACTED}&page=2`],
    [
      `/x?q=it's+${encodeURIComponent("/reset-password?token=r-1")}`,
      `/x?q=${encodeURIComponent(`it's /reset-password?token=${REDACTED}`)}`,
    ],
    [
      "/x?a=1;b=2;c=3;d=4;e=5;f=6;g=7;h=8?token=t",
      `/x?a=1;b=2;c=3;d=4;e=5;f=6;g=7;h=8?token=${REDACTED}`,
    ],
    [
      "https://storage.example.com/f.png?X-Amz-Signature=abc&X-Amz-Date=1",
      `https://storage.example.com/f.png?X-Amz-Signature=${REDACTED}&X-Amz-Date=1`,
    ],
    // An address under any name, a "+" before its "@" included, raw or
    // encoded.
    ["/admin/users?user=ops%40example.com", `/admin/users?user=${REDACTED}`],
    ["/admin/users?user=ops%2B%40example.com", `/admin/users?user=${REDACTED}`],
    ["/x?to=user+@example.com&tab=1", `/x?to=${REDACTED}&tab=1`],
    // A computer's name, which is often its owner's: in a link to the
    // approval page (SECRT-3997), and in one a sign-in carries on.
    [
      "/auth/authorize?client_id=autogpt-local-executor&computer_name=Nicks-MacBook-Pro&scope=CONNECT_LOCAL_EXECUTOR",
      `/auth/authorize?client_id=autogpt-local-executor&computer_name=${REDACTED}&scope=CONNECT_LOCAL_EXECUTOR`,
    ],
    [
      "/auth/authorize?computerName=Nick%E2%80%99s+MacBook+Pro&tab=1",
      `/auth/authorize?computerName=${REDACTED}&tab=1`,
    ],
    [
      `/login?next=${encodeURIComponent("/auth/authorize?client_id=x&computer_name=Nicks-MacBook-Pro")}`,
      `/login?next=${encodeURIComponent(`/auth/authorize?client_id=x&computer_name=${REDACTED}`)}`,
    ],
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
      `/login?next=${encodeURIComponent(`/link/${REDACTED}?id=7&auth_date=${REDACTED}&hash=${REDACTED}`)}`,
    ],
    ["/login?next=%2Fshare%2Fs-1", `/login?next=%2Fshare%2F${ENCODED}`],
    // An organization invitation's page sends a signed-out visitor through
    // sign-up and back (org/invite/[token]/helpers.ts).
    [
      "/signup?next=%2Forg%2Finvite%2Fi-1",
      `/signup?next=%2Forg%2Finvite%2F${ENCODED}`,
    ],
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
    // A value inside it runs to the next "&" or "#", whatever was encoded in
    // it, and an "=" left unencoded still leaves the rest to be decoded.
    [
      "/login?next=%2Fx%3Fpassword%3Dbefore%27after",
      `/login?next=%2Fx%3Fpassword%3D${ENCODED}`,
    ],
    [
      "/login?next=%2Fx%3Fpassword%3Dtyped%20with%20spaces%26tab%3D1",
      `/login?next=%2Fx%3Fpassword%3D${ENCODED}%26tab%3D1`,
    ],
    [
      "/login?next=%2Freset-password%3Ftoken=r-1",
      `/login?next=${encodeURIComponent(`/reset-password?token=${REDACTED}`)}`,
    ],
    [
      `/login?next=${encodeURIComponent(`/x?q=it's ${encodeURIComponent("/reset-password?token=r-1")}`)}`,
      `/login?next=${encodeURIComponent(`/x?q=${encodeURIComponent(`it's /reset-password?token=${REDACTED}`)}`)}`,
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
    // HTML-escaped, as an element's attributes are recorded, and with a quote
    // inside, as an element chain escapes it.
    [
      'a:attr__href="/reset-password?tab=1&amp;token=r3s3t"nth-child="1"',
      `a:attr__href="/reset-password?tab=1&amp;token=${REDACTED}"nth-child="1"`,
    ],
    [
      'a:attr__href="/x?token=ab\\"cd"nth-child="1"',
      `a:attr__href="/x?token=${REDACTED}"nth-child="1"`,
    ],
    // Pages and routes whose own path is the credential, quoted too.
    ["/link/t-1?platform=discord", `/link/${REDACTED}?platform=discord`],
    [
      'a:attr__href="/share/chat/s-1"nth-child="2"',
      `a:attr__href="/share/chat/${REDACTED}"nth-child="2"`,
    ],
    ["https://h/share/chat/s-1", `https://h/share/chat/${REDACTED}`],
    ["https://h/org/invite/i-1", `https://h/org/invite/${REDACTED}`],
    [
      'a:attr__href="/org/invite/i-1"nth-child="1"',
      `a:attr__href="/org/invite/${REDACTED}"nth-child="1"`,
    ],
    [
      "https://h/api/auth/reset-password/r3s3t?callbackURL=https%3A%2F%2Fh%2Freset-password",
      `https://h/api/auth/reset-password/${REDACTED}?callbackURL=https%3A%2F%2Fh%2Freset-password`,
    ],
    ["/API/Invitations/i-1/accept", `/API/Invitations/${REDACTED}/accept`],
    // A path's token where free text starts a URL with a bracket or an "=".
    [
      "see (/link/l1nk-t0k3n) or <https://h/share/s-1>",
      `see (/link/${REDACTED}) or <https://h/share/${REDACTED}>`,
    ],
    ["a href=/link/l1nk-t0k3n b", `a href=/link/${REDACTED} b`],
    // The Briefing footer's one-click link, which works without a session,
    // in its own page's URL and in a redirect.
    [
      "https://platform.agpt.co/settings/account?f=off&t=dXNlcjpzaWc%3D",
      `https://platform.agpt.co/settings/account?f=off&t=${REDACTED}`,
    ],
    [
      "/settings/account?f=off&%74=abc",
      `/settings/account?f=off&%74=${REDACTED}`,
    ],
    [
      `/login?next=${encodeURIComponent("/settings/account?f=weekly&t=dXNlcjpzaWc=")}`,
      `/login?next=${encodeURIComponent(`/settings/account?f=weekly&t=${REDACTED}`)}`,
    ],
    // An address goes whole with the value, whatever else in it was masked.
    ["/x?q=ops%40example.com%20%2Fshare%2Fs-1", `/x?q=${REDACTED}`],
  ])("masks %s", (text, expected) => {
    expect(redactURLSecrets(text)).toBe(expected);
  });

  it.each([
    "https://platform.agpt.co/library?sort=updated&folder=f-1",
    "/marketplace/search?searchTerm=email+writer&page=2",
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
    'a:attr__href="/share/chat/[token]"nth-child="1"',
    "see (/link/[token])",
    "/org/invite/[token]",
    // A `t` anywhere but the footer's link: a YouTube link's is a time.
    "https://www.youtube.com/watch?v=abc&t=42s",
  ])("keeps %s", (text) => {
    expect(redactURLSecrets(text)).toBe(text);
  });

  // Encoded once more than the first, the second is only read once the first
  // is masked.
  it("masks each share in a value, however deeply each was encoded", () => {
    const masked = redactURLSecrets("/x?q=%2Fshare%2Fs-1%20%252Fshare%252Fs-2");

    expect(decodedFully(masked)).toBe(
      `/x?q=/share/${REDACTED} /share/${REDACTED}`,
    );
  });
});

// Every string of every event goes through it on the page's main thread, and
// a link can be crafted, so each of these, at posthog-js's longest property,
// is read once: a check that read it again from every position would take
// seconds.
describe("redactURLSecrets on a crafted value", () => {
  it.each([
    ["with no address", `?q=${"a".repeat(LONGEST_PROPERTY)}`],
    ["ending at an @", `?q=${"a.".repeat(LONGEST_PROPERTY / 2)}@`],
    [
      "inside an encoded redirect",
      `?next=${encodeURIComponent(`/x?next=${encodeURIComponent(`/y?q=${"b".repeat(60_000)}`)}`)}`,
    ],
    [
      "three redirects deep, each read again once masked",
      redirectsIn(3, `?z=${"b".repeat(60_000)}`),
    ],
  ])(
    "masks one %s in under a second",
    (_, text) => {
      expect(fastestTryMs(() => redactURLSecrets(text))).toBeLessThan(
        CRAFTED_INPUT_LIMIT_MS,
      );
    },
    CRAFTED_INPUT_TEST_TIMEOUT_MS,
  );

  it.each([
    ["run of @s with no domain", `?q=${`x@${"a".repeat(62)}.`.repeat(1_000)}`],
    ["name that never meets its =", `x=1${"?a".repeat(LONGEST_PROPERTY / 2)}`],
    ["text after a quote", `="${"a".repeat(LONGEST_PROPERTY)}`],
  ])("keeps a long %s as it is", (_, text) => {
    expect(redactURLSecrets(text)).toBe(text);
  });

  it("masks a secret after sixteen thousand parameters", () => {
    const parameters = "x=1;".repeat(LONGEST_PROPERTY / 4);

    expect(redactURLSecrets(`#${parameters}token=t`)).toBe(
      `#${parameters}token=${REDACTED}`,
    );
  });
});

// `text` as the value of a parameter in a URL, `levels` times over.
function redirectsIn(levels: number, text: string) {
  let url = text;
  for (let level = 0; level < levels; level++) {
    url = `?a=${encodeURIComponent(url)}`;
  }
  return url;
}

function decodedFully(text: string) {
  let decoded = text;
  for (let next = decodeURIComponent(decoded); next !== decoded; ) {
    decoded = next;
    next = decodeURIComponent(decoded);
  }
  return decoded;
}

function encodedTimes(times: number, text: string) {
  let encoded = text;
  for (let time = 0; time < times; time++) {
    encoded = encodeURIComponent(encoded);
  }
  return encoded;
}
