const COMBINING_MARKS_RE = /[\u0300-\u036f]/g;
const SEPARATOR_RE = /[\s._/-]+/g;

const SERVICE_SEARCH_ALIASES: Readonly<Record<string, readonly string[]>> = {
  highlevel: ["gohighlevel", "go high level", "ghl", "leadconnector"],
  microsoft: ["outlook", "microsoft 365", "office 365", "m365"],
  quickbooks: ["qbo", "intuit", "quickbooks online"],
  sam_gov: ["samgov", "sam gov"],
};

export function normalizeSearchText(text: string): string {
  return text.normalize("NFKD").replace(COMBINING_MARKS_RE, "").toLowerCase();
}

function compactSearchText(text: string): string {
  return normalizeSearchText(text).replace(SEPARATOR_RE, "");
}

function canonicalAliasKey(serviceId: string): string {
  const slug = serviceId.toLowerCase().replace(/^mcp_(?=.)/, "");
  return slug === "microsoft_365_copilot" ? "microsoft" : slug;
}

export function serviceSearchAliases(serviceId: string): readonly string[] {
  const key = canonicalAliasKey(serviceId);
  return Object.hasOwn(SERVICE_SEARCH_ALIASES, key)
    ? SERVICE_SEARCH_ALIASES[key]
    : [];
}

export function matchesSearchTerms(
  terms: readonly (string | null | undefined)[],
  query: string,
): boolean {
  const normalizedQuery = normalizeSearchText(query.trim());
  if (!normalizedQuery) return true;
  const compactQuery = compactSearchText(normalizedQuery);
  return terms.some((term) => {
    if (!term) return false;
    const normalizedTerm = normalizeSearchText(term);
    if (normalizedTerm.includes(normalizedQuery)) return true;
    return (
      compactQuery.length > 0 &&
      compactSearchText(normalizedTerm).includes(compactQuery)
    );
  });
}

export function matchesSearchDescription(
  description: string | null | undefined,
  query: string,
): boolean {
  const normalizedQuery = normalizeSearchText(query.trim());
  if (!normalizedQuery) return true;
  return Boolean(
    description && normalizeSearchText(description).includes(normalizedQuery),
  );
}
