// A provider whose sign-in lives on each account's own server asks for that
// server before the sign-in window opens. Mirrors the backend's rule for it
// (backend/blocks/zendesk/_account.py, account_host), which checks it again.
// Backend tests read this file: blocks/zendesk/_account_test.py compares
// ZENDESK_LABEL and ZENDESK_OWN_SUBDOMAINS with the backend's, and
// integrations/oauth/server_scoped_test.py compares OAUTH_SERVER_RULES' keys
// with the providers whose handler is a ServerScopedOAuthHandler.

export type ServerCheck = { host: string } | { error: string };

interface OAuthServerRule {
  label: string;
  placeholder: string;
  hint: string;
  check: (text: string) => ServerCheck;
}

const ZENDESK_DOMAIN = ".zendesk.com";
const ZENDESK_LABEL = /^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$/;
const ZENDESK_OWN_SUBDOMAINS = new Set([
  "api",
  "apps",
  "assets",
  "blog",
  "community",
  "developer",
  "developers",
  "help",
  "marketplace",
  "mcp",
  "partners",
  "static",
  "status",
  "support",
  "www",
  "zis",
]);
const ENTER_ZENDESK_ADDRESS =
  "Enter your Zendesk account's address, like yourcompany.zendesk.com, or just yourcompany.";
// Printable ASCII only: URL() would turn other text into punycode, which the
// backend refuses.
const PRINTABLE_ASCII = /^[\x21-\x7e]+$/;

export function normalizeZendeskServer(text: string): ServerCheck {
  const trimmed = text.trim();
  if (!PRINTABLE_ASCII.test(trimmed) || trimmed.includes("\\")) {
    return { error: ENTER_ZENDESK_ADDRESS };
  }
  // A bare first part names the account. Without the domain, URL() would
  // read a numeric one, such as 12345 or 0x1f, as an IPv4 address.
  const address = ZENDESK_LABEL.test(trimmed.toLowerCase())
    ? `${trimmed}${ZENDESK_DOMAIN}`
    : trimmed;
  let url: URL;
  try {
    url = new URL(address.includes("://") ? address : `https://${address}`);
  } catch {
    return { error: ENTER_ZENDESK_ADDRESS };
  }
  const label = url.hostname.endsWith(ZENDESK_DOMAIN)
    ? url.hostname.slice(0, -ZENDESK_DOMAIN.length)
    : url.hostname;
  if (
    url.protocol !== "https:" ||
    url.username ||
    url.password ||
    (url.port && url.port !== "443") ||
    !ZENDESK_LABEL.test(label)
  ) {
    return { error: ENTER_ZENDESK_ADDRESS };
  }
  if (ZENDESK_OWN_SUBDOMAINS.has(label)) {
    return {
      error: `${label}${ZENDESK_DOMAIN} is Zendesk's own site, not an account. Enter your company's Zendesk address, like yourcompany.zendesk.com.`,
    };
  }
  return { host: `${label}${ZENDESK_DOMAIN}` };
}

const OAUTH_SERVER_RULES: Record<string, OAuthServerRule> = {
  zendesk: {
    label: "Zendesk address",
    placeholder: "yourcompany.zendesk.com",
    hint: "Your company's Zendesk address. Paste any page of it, or type just the first part.",
    check: normalizeZendeskServer,
  },
};

export function getOAuthServerRule(provider: string) {
  return OAUTH_SERVER_RULES[provider] ?? null;
}
