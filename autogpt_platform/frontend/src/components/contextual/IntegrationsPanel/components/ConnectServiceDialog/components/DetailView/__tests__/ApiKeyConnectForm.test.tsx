import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it, vi } from "vitest";

import { ApiKeyConnectForm } from "../ApiKeyConnectForm";

describe("ApiKeyConnectForm", () => {
  it("uses a neutral API key placeholder instead of OpenAI's sk-... prefix for non-OpenAI providers like SAM.gov", () => {
    render(
      <ApiKeyConnectForm
        provider="sam_gov"
        providerName="SAM.gov"
        onSuccess={vi.fn()}
      />,
    );

    const apiKeyInput = screen.getByLabelText("API key");
    expect(apiKeyInput.getAttribute("placeholder")).toBe("Paste your API key");
    expect(apiKeyInput.getAttribute("placeholder")).not.toContain("sk-");
  });
});
