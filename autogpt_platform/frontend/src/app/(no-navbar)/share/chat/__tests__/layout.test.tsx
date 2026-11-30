import { describe, expect, test } from "vitest";
import { render, screen } from "@/tests/integrations/test-utils";
import SharedChatLayout, { metadata } from "../layout";

describe("SharedChatLayout", () => {
  test("exports chat-specific metadata with noindex robots directive", () => {
    expect(metadata.title).toBe("Shared Chat - AutoGPT");
    expect(metadata.description).toBe("View shared chat conversation");
    expect(metadata.robots).toBe("noindex, nofollow");
  });

  test("renders children", () => {
    render(
      <SharedChatLayout>
        <div data-testid="child">Chat content</div>
      </SharedChatLayout>,
    );

    expect(screen.getByTestId("child")).toHaveTextContent("Chat content");
  });
});
