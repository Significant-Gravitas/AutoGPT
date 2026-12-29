// A provider whose sign-in lives on each account's own server asks for that
// server before the sign-in window opens. Each check here mirrors the backend's
// rule, which checks the answer again: account_host in
// backend/blocks/zendesk/_account.py and account_server in
// backend/blocks/clover/_regions.py.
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

const CLOVER_NORTH_AMERICA = "www.clover.com";
const CLOVER_SERVERS = [
  CLOVER_NORTH_AMERICA,
  "www.eu.clover.com",
  "www.la.clover.com",
  "sandbox.dev.clover.com",
];

// Empty is North America. The backend decides whether the sandbox may be used.
export function normalizeCloverServer(text: string): ServerCheck {
  const trimmed = text.trim();
  if (!trimmed) return { host: CLOVER_NORTH_AMERICA };
  let url: URL | null = null;
  try {
    url = new URL(trimmed.includes("://") ? trimmed : `https://${trimmed}`);
  } catch {
    // Not an address; answered below like any other wrong one.
  }
  const host = CLOVER_SERVERS.find(
    (server) =>
      url?.hostname === server ||
      url?.hostname === server.replace(/^www\./, ""),
  );
  if (host) return { host };
  return {
    error:
      "Leave this empty for a business in the US or Canada. For Europe enter www.eu.clover.com, and for Latin America www.la.clover.com.",
  };
}

const OAUTH_SERVER_RULES: Record<string, OAuthServerRule> = {
  clover: {
    label: "Clover address (outside the US and Canada)",
    placeholder: "www.eu.clover.com",
    hint: "Leave empty in the US and Canada. Elsewhere, paste the address of your Clover dashboard.",
    check: normalizeCloverServer,
  },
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
