import { act, render, screen } from "@/tests/integrations/test-utils";
import { toast as sonnerToast } from "sonner";
import { afterEach, expect, it } from "vitest";
import { toast } from "../use-toast";
import { Toaster } from "../toaster";

afterEach(() => {
  act(() => void sonnerToast.dismiss());
});

it("keeps a private notice, and only that, out of what clicks and replays record", async () => {
  render(<Toaster />);
  act(() => {
    toast({ title: "Copied the message for ana@example.com", isPrivate: true });
    toast({ title: "Saved" });
  });

  const named = await screen.findByText(/ana@example\.com/);
  expect(named.closest(".ph-no-capture")).not.toBeNull();
  expect(screen.getByText("Saved").closest(".ph-no-capture")).toBeNull();
});
