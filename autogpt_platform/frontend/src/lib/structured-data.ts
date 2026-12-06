import type { StoreAgentDetails } from "@/app/api/__generated__/models/storeAgentDetails";
import { getSiteUrl } from "@/lib/metadata";

// The same node agpt.co publishes. Sharing its @id makes the two sites one
// organization to search engines.
export const AUTOGPT_ORGANIZATION = {
  "@context": "https://schema.org",
  "@type": "Organization",
  "@id": "https://agpt.co/#organization",
  name: "AutoGPT",
  url: "https://agpt.co/",
  logo: {
    "@type": "ImageObject",
    "@id": "https://agpt.co/#logo",
    url: "https://agpt.co/logo.png",
    width: 790,
    height: 356,
  },
  sameAs: [
    "https://github.com/Significant-Gravitas/AutoGPT",
    "https://discord.gg/autogpt",
    "https://x.com/Auto_GPT",
    "https://www.reddit.com/r/AutoGPT/",
  ],
};

export function buildSoftwareApplication(
  agent: StoreAgentDetails,
  path: string,
) {
  const siteUrl = getSiteUrl();
  const description = agent.description?.trim() || agent.sub_heading?.trim();
  const categories = (agent.categories ?? [])
    .map((category) => category.trim())
    .filter(Boolean);

  return {
    "@context": "https://schema.org",
    "@type": "SoftwareApplication",
    name: agent.agent_name,
    ...(description ? { description } : {}),
    url: new URL(path, siteUrl).toString(),
    ...(categories.length > 0 ? { applicationCategory: categories } : {}),
    operatingSystem: "Web",
    author: {
      "@type": "Person",
      name: agent.creator,
      url: new URL(
        `/marketplace/creator/${encodeURIComponent(agent.creator)}`,
        siteUrl,
      ).toString(),
    },
  };
}

// With "<" escaped, no value can close the script element early.
export function serializeStructuredData(data: object): string {
  return JSON.stringify(data).replace(/</g, "\\u003c");
}
