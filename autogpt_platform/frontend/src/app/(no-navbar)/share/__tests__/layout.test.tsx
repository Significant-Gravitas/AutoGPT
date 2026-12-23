import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { render } from "@/tests/integrations/test-utils";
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
});
