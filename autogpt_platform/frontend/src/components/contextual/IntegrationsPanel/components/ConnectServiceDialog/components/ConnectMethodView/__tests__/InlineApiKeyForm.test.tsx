import { render, screen } from "@/tests/integrations/test-utils";
import { useForm } from "react-hook-form";
import { describe, expect, it, vi } from "vitest";

import type { ApiKeyConnectFormValues } from "../../DetailView/schema";
import { InlineApiKeyForm } from "../InlineApiKeyForm";

function SamGovInlineApiKeyForm() {
  const form = useForm<ApiKeyConnectFormValues>({
    defaultValues: { title: "", apiKey: "", expiresAt: "" },
  });
  return (
    <InlineApiKeyForm form={form} providerName="SAM.gov" onSubmit={vi.fn()} />
  );
}

describe("InlineApiKeyForm", () => {
  it("uses a neutral API key placeholder instead of OpenAI's sk-... prefix for non-OpenAI providers like SAM.gov", () => {
    render(<SamGovInlineApiKeyForm />);

    const apiKeyInput = screen.getByLabelText("API key");
    expect(apiKeyInput.getAttribute("placeholder")).toBe("Paste your API key");
    expect(apiKeyInput.getAttribute("placeholder")).not.toContain("sk-");
  });
});
