const COMBINING_MARKS_RE = /[\u0300-\u036f]/g;
const SEPARATOR_RE = /[\s._/-]+/g;

// Other names a service goes by, keyed by the service id the backend sends.
// Spacing and punctuation need no entry: "go high level" and "samgov" match
// through the matcher.
const SERVICE_SEARCH_ALIASES: Readonly<Record<string, readonly string[]>> = {
  highlevel: ["gohighlevel", "ghl", "leadconnector"],
  microsoft: ["outlook", "microsoft 365", "office 365", "m365"],
  quickbooks: ["qbo", "intuit", "quickbooks online"],
  xai: ["grok"],
};

export function normalizeSearchText(text: string): string {
  return text.normalize("NFKD").replace(COMBINING_MARKS_RE, "").toLowerCase();
}

function compactSearchText(text: string): string {
  return normalizeSearchText(text).replace(SEPARATOR_RE, "");
}

export function serviceSearchAliases(serviceId: string): readonly string[] {
  return Object.hasOwn(SERVICE_SEARCH_ALIASES, serviceId)
    ? SERVICE_SEARCH_ALIASES[serviceId]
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
