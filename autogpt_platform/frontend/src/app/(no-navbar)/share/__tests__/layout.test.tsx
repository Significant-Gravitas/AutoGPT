import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { SandboxedHtmlFrame } from "@/components/contextual/SandboxedHtmlFrame/SandboxedHtmlFrame";
import { render, screen } from "@/tests/integrations/test-utils";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import ShareLayout from "../layout";

describe("ShareLayout", () => {
  it("draws only pictures kept here, on every shared page", () => {
    const { container } = render(
      <ShareLayout>
        <ExpertAvatar name="Ada" avatarUrl="https://pictures.example/a.png" />
      </ShareLayout>,
    );
    expect(container.innerHTML).toContain("expert-general-01");
    expect(container.innerHTML).not.toContain("pictures.example");
  });

  it("loads HTML previews in a page of their own", () => {
    render(
      <ShareLayout>
        <SandboxedHtmlFrame html="<h1>Hi</h1>" title="Preview" />
      </ShareLayout>,
    );
    const frame = screen.getByTitle("Preview");
    expect(frame.getAttribute("src")).toBe("/api/shared-preview");
  });

  // A client-side navigation would take this page's policy along
  // (`LeaveByPageLoad.tsx`), and only links are watched for.
  it("holds no code of its own that asks for the router", () => {
    const folder = join(process.cwd(), "src/app/(no-navbar)/share");
    const files = readdirSync(folder, { recursive: true, encoding: "utf8" });
    const code = files.filter((file) => /(?<!\.test)\.tsx?$/.test(file));
    expect(code.length).toBeGreaterThan(5);
    for (const file of code) {
      expect(readFileSync(join(folder, file), "utf8"), file).not.toMatch(
        /\b(?:useRouter|permanentRedirect|redirect)\b/,
      );
    }
  });
});
