import { render } from "@/tests/integrations/test-utils";
import { describe, expect, it } from "vitest";

import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "../Sheet";

function popupOf(motion?: "slide" | "still") {
  render(
    <Sheet open>
      <SheetContent motion={motion}>
        <SheetTitle>Max</SheetTitle>
        <SheetDescription>Sales Development Rep</SheetDescription>
      </SheetContent>
    </Sheet>,
  );
  const popup = document.querySelector('[data-slot="sheet-popup"]');
  if (!popup) throw new Error("no sheet");
  return popup;
}

describe("Sheet", () => {
  it("slides by default, whatever the person's motion setting", () => {
    const popup = popupOf();

    expect(popup.className).toContain("data-[state=open]:animate-in");
    expect(popup.className).not.toContain("motion-reduce:");
  });

  it("opens and closes in place under reduced motion when its motion is still", () => {
    const popup = popupOf("still");

    expect(popup.className).toContain(
      "motion-reduce:data-[state=open]:animate-none",
    );
    expect(popup.className).toContain(
      "motion-reduce:data-[state=closed]:animate-none",
    );
  });
});
