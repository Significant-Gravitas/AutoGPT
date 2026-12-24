import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import type { ReactElement, ReactNode } from "react";
import { describe, expect, test } from "vitest";
import { PAGE_TITLES } from "@/playwright/journeys/route-table";
import { render, screen } from "@/tests/integrations/test-utils";

// A shared page's tab and link preview come from its metadata, which Next
// merges from the layouts above the page: a deeper layout's keys replace a
// shallower one's. Each kind of share names what was shared, in both
// (#17598). The root layout is left out: its fonts don't load under Vitest.

interface Layout {
  default: (props: { children: ReactNode }) => ReactNode;
  metadata?: Metadata;
}

interface SharePage {
  route: string;
  layouts: Layout[];
  metadata: Metadata;
}

const SHARE_DIR = path.resolve(__dirname, "..");

async function loadSharePage(pageFile: string): Promise<SharePage> {
  const folders = path.dirname(pageFile).split(path.sep);
  const layouts: Layout[] = [];
  for (let depth = 0; depth <= folders.length; depth++) {
    const file = path.join(SHARE_DIR, ...folders.slice(0, depth), "layout.tsx");
    if (fs.existsSync(file)) {
      layouts.push(await import(/* @vite-ignore */ file));
    }
  }
  return {
    route: `/share/${folders.join("/")}`,
    layouts,
    metadata: layouts.reduce<Metadata>(
      (merged, layout) => ({ ...merged, ...layout.metadata }),
      {},
    ),
  };
}

const SHARE_PAGES = await Promise.all(
  fs
    .readdirSync(SHARE_DIR, { recursive: true, encoding: "utf8" })
    .filter((file) => path.basename(file) === "page.tsx")
    .map(loadSharePage),
);

function metadataOf(route: string) {
  const page = SHARE_PAGES.find((sharePage) => sharePage.route === route);
  if (!page) throw new Error(`No share page at ${route}`);
  return page.metadata;
}

test("finds both kinds of share page", () => {
  expect(SHARE_PAGES.map((page) => page.route)).toEqual(
    expect.arrayContaining(["/share/[token]", "/share/chat/[token]"]),
  );
});

test("a shared chat names itself as a chat", () => {
  const chat = metadataOf("/share/chat/[token]");

  expect(chat.title).toBe("Shared Chat - AutoGPT");
  expect(chat.openGraph?.title).toBe("Shared Chat - AutoGPT");
  expect(chat.description).toBe("View shared chat conversation");
});

test("a shared run names itself as a workflow run", () => {
  const run = metadataOf("/share/[token]");

  expect(run.title).toBe("Shared Workflow Run - AutoGPT");
  expect(run.openGraph?.title).toBe("Shared Workflow Run - AutoGPT");
  expect(run.description).toBe("View shared workflow run results");
});

test("no two kinds of share page share a title", () => {
  const titles = SHARE_PAGES.map((page) => page.metadata.title);

  expect(new Set(titles).size).toBe(titles.length);
});

describe.each(SHARE_PAGES)("$route", ({ route, layouts, metadata }) => {
  test("names the tab with the title the route crawl checks for", () => {
    expect(PAGE_TITLES[route]).toEqual(expect.any(String));
    expect(metadata.title).toBe(PAGE_TITLES[route]);
  });

  test("gives a link preview the tab's title and the page's description", () => {
    expect(metadata.openGraph).toMatchObject({
      title: metadata.title,
      description: metadata.description,
    });
    expect(metadata.twitter).toMatchObject({
      title: metadata.title,
      description: metadata.description,
    });
  });

  test("stays out of search results", () => {
    expect(metadata.robots).toBe("noindex, nofollow");
  });

  test("renders its page", () => {
    render(
      layouts.reduceRight<ReactElement>(
        (children, { default: SegmentLayout }) => (
          <SegmentLayout>{children}</SegmentLayout>
        ),
        <p>The page itself</p>,
      ),
    );

    expect(screen.getByText("The page itself")).toBeDefined();
  });
});
