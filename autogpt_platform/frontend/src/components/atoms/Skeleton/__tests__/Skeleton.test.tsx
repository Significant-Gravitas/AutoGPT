import { render } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";

import { Skeleton } from "../Skeleton";

function blockOf(container: HTMLElement) {
  const block = container.querySelector('[data-slot="skeleton"]');
  if (!block) throw new Error("no skeleton");
  return block;
}

describe("Skeleton", () => {
  it("pulses by default, whatever the person's motion setting", () => {
    const { container } = render(<Skeleton className="h-4 w-48" />);

    const block = blockOf(container);
    expect(block.className).toContain("animate-pulse");
    expect(block.className).not.toContain("motion-reduce:animate-none");
  });

  it("stops pulsing under reduced motion when its motion is still", () => {
    const { container } = render(
      <Skeleton motion="still" className="h-4 w-48" />,
    );

    expect(blockOf(container).className).toContain(
      "motion-reduce:animate-none",
    );
  });
});
