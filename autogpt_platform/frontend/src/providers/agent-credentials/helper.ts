// Names that keep providers apart where several are shown together, as in a
// run form's provider choice: Codex signs in to OpenAI, but next to the
// OpenAI API key provider it needs its own name.
const distinctNames: Record<string, string> = {
  openai: "OpenAI",
  codex: "OpenAI Codex",
};

// Helper function to convert provider names to display names
export function toDisplayName(
  provider: unknown,
  { distinct = false }: { distinct?: boolean } = {},
): string {
  if (typeof provider !== "string" || provider.length === 0) return "";

  if (distinct && distinctNames[provider]) {
    return distinctNames[provider];
  }

  // Special cases that need manual handling
  const specialCases: Record<string, string> = {
    aiml_api: "AI/ML API",
    d_id: "D-ID",
    e2b: "E2B",
    heygen: "HeyGen",
    llama_api: "Llama API",
    xai: "xAI",
    codex: "OpenAI",
    open_router: "Open Router",
    smtp: "SMTP",
    revid: "Rev.ID",
    sam_gov: "SAM.gov",
    sandbox_co_in: "Sandbox.co.in",
    callrail: "CallRail",
    shipstation: "ShipStation",
  };

  if (specialCases[provider]) {
    return specialCases[provider];
  }

  // General case: convert snake_case to Title Case
  return provider
    .split(/[_-]/)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}

// Provider display names are now generated dynamically by toDisplayName function
