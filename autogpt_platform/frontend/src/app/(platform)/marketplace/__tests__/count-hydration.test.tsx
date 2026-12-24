import type { MarketplaceSkill } from "@/app/api/__generated__/models/marketplaceSkill";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { renderToString } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FeaturedAgentCard } from "../components/FeaturedAgentCard/FeaturedAgentCard";
import { ShelfMoreButton } from "../components/Shelf/ShelfMoreButton";
import { SkillCard } from "../components/SkillsSection/components/SkillCard";
import { StoreCard } from "../components/StoreCard/StoreCard";
import { WorkflowTile } from "../components/WorkflowsShelf/components/WorkflowTile";

const AGENT: StoreAgent = {
  slug: "digest",
  agent_name: "Digest",
  agent_image: "",
  creator: "ada",
  creator_avatar: "",
  sub_heading: "",
  description: "Sums up your week",
  runs: 1234,
  rating: 0,
  agent_graph_id: "",
};

const SKILL: MarketplaceSkill = {
  slug: "triage",
  name: "triage",
  title: "Triage",
  description: "Sorts your inbox",
  categories: [],
  required_providers: [],
  install_count: 1234,
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe("a marketplace count when the browser and server locales differ", () => {
  it.each<[string, ReactElement, string]>([
    [
      "shelf's load button",
      <ShelfMoreButton
        key="shelf"
        isExpanded={false}
        count={1234}
        noun="skills"
        onToggle={() => {}}
      />,
      "Load all 1,234 skills",
    ],
    [
      "workflow card",
      <StoreCard
        key="store"
        agentName="Digest"
        agentImage=""
        description="Sums up your week"
        runs={1234}
        rating={0}
        onClick={() => {}}
        avatarSrc=""
      />,
      "1,234 runs",
    ],
    [
      "featured workflow card",
      <FeaturedAgentCard
        key="featured"
        agent={AGENT}
        backgroundColor="bg-violet-50"
      />,
      "1,234 runs",
    ],
    ["workflow tile", <WorkflowTile key="tile" agent={AGENT} />, "1,234 runs"],
    [
      "skill card",
      <SkillCard key="skill" skill={SKILL} isInstalled={false} />,
      "1,234 installed",
    ],
  ])("hydrates on a %s", (_, card, count) => {
    const toLocaleString = Number.prototype.toLocaleString;
    let defaultLocale = "en-US";
    vi.spyOn(Number.prototype, "toLocaleString").mockImplementation(function (
      this: number,
      locales,
      options,
    ) {
      return toLocaleString.call(this, locales ?? defaultLocale, options);
    });
    const ui = <TooltipProvider>{card}</TooltipProvider>;
    const container = document.createElement("div");
    container.innerHTML = renderToString(ui);
    expect(container.textContent).toContain(count);

    defaultLocale = "de-DE";
    const hydrationErrors: string[] = [];
    render(ui, {
      container,
      hydrate: true,
      onRecoverableError: (error) => hydrationErrors.push(String(error)),
    });
    expect(hydrationErrors).toEqual([]);
    expect(container.textContent).toContain(count);
  });

  it("is formatted the same whatever locale the runtime defaults to", async () => {
    const NumberFormat = Intl.NumberFormat;
    vi.spyOn(Intl, "NumberFormat").mockImplementation(function (
      locales?: Intl.LocalesArgument,
      options?: Intl.NumberFormatOptions,
    ) {
      return new NumberFormat(locales ?? "de-DE", options);
    } as unknown as typeof Intl.NumberFormat);
    vi.resetModules();
    const { formatMarketplaceCount } = await import(
      "../formatMarketplaceCount"
    );

    expect(formatMarketplaceCount(1234)).toBe("1,234");
  });
});
