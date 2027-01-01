import userEvent from "@testing-library/user-event";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import {
  render as baseRender,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { turnOnOrganizations } from "@/tests/integrations/company";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import type { MessagePart } from "../../ChatMessagesContainer/helpers";
import { AnsweredQuestionsContext } from "../../QuestionDock/AnsweredQuestionsContext";
import type { PendingQuestions } from "../../QuestionDock/helpers";
import { PendingQuestionsContext } from "../../QuestionDock/PendingQuestionsContext";
import { ToolChain } from "../ToolChain";
import { expectTypingKept } from "@/tests/integrations/typing";

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
  useToast: () => ({ toast: vi.fn(), dismiss: vi.fn() }),
}));

vi.mock("../../SetupRequirementsCard/SetupRequirementsCard", async () => {
  const { useContext, useEffect, useId } = await import("react");
  const { ChainActionsContext } = await import("../chainActions");

  interface MockProps {
    output: { setup_info?: { agent_name?: string } };
  }

  function SetupRequirementsCard({ output }: MockProps) {
    const chainActions = useContext(ChainActionsContext);
    const owner = useId();
    const name = output.setup_info?.agent_name ?? "Integration";
    useEffect(() => {
      if (!chainActions) return;
      chainActions.register(owner, {
        id: name,
        ready: name !== "NotReady",
        buildMessage: () =>
          name === "Silent" ? null : `Connected ${name}. Please continue.`,
      });
      return () => chainActions.unregister(owner);
    }, [chainActions, name, owner]);
    return <div>{`setup-card-${name}`}</div>;
  }

  return { SetupRequirementsCard };
});

function reasoningPart(text: string): MessagePart {
  return { type: "reasoning", text, state: "done" } as MessagePart;
}

function toolPart(
  toolName: string,
  state: string,
  extras: Record<string, unknown> = {},
): MessagePart {
  return {
    type: `tool-${toolName}`,
    state,
    toolCallId: `call-${toolName}`,
    input: {},
    output: undefined,
    ...extras,
  } as MessagePart;
}

function commandPart(id: string, command: string, stdout = "out") {
  return toolPart("bash_exec", "output-available", {
    toolCallId: id,
    input: { command },
    output: { stdout, exit_code: 0 },
  });
}

function getPanel(header: HTMLElement): HTMLElement | null {
  const panelId = header.getAttribute("aria-controls");
  return panelId ? document.getElementById(panelId) : null;
}

// An action row shares its label with the chain heading, and both are
// collapse toggles now — only the chain header owns the panel.
function getChainHeader(name: RegExp): HTMLElement {
  const header = screen
    .getAllByRole("button", { name })
    .find((button) => button.hasAttribute("aria-controls"));
  if (!header) throw new Error(`No chain header matching ${name}`);
  return header;
}

// The row's own toggle is the one without a panel — its `aria-expanded` says
// whether the row's card is showing.
function getRowToggle(name: RegExp): HTMLElement {
  const toggle = screen
    .getAllByRole("button", { name })
    .find((button) => !button.hasAttribute("aria-controls"));
  if (!toggle) throw new Error(`No row toggle matching ${name}`);
  return toggle;
}

describe("ToolChain", () => {
  beforeEach(() => {
    onSend.mockClear();
    vi.mocked(toast).mockClear();
  });

  afterEach(() => {
    useCopilotUIStore.setState((state) => ({
      artifactPanel: { ...state.artifactPanel, isOpen: false },
    }));
  });

  it("names a person's experts as the app does with organizations on", async () => {
    turnOnOrganizations();
    onTestFinished(() => void vi.unstubAllEnvs());
    render(
      <ToolChain
        parts={[
          toolPart("list_team", "output-available", {
            output: { members: [{ name: "Max" }] },
          }),
        ]}
        isStreaming={false}
      />,
    );
    await userEvent.click(getChainHeader(/^Changed your experts/));
    expect(await screen.findByText("Checked your experts")).toBeDefined();
  });

  it("renders nothing when no parts map to chain rows", () => {
    const { container } = render(<ToolChain parts={[]} isStreaming={false} />);

    expect(container.textContent).toBe("");
  });

  it("collapses a settled chain to a summary heading and expands on click", async () => {
    const user = userEvent.setup();
    render(
      <ToolChain
        parts={[
          reasoningPart("Compare the options first"),
          toolPart("web_search", "output-available", {
            input: { query: "copilot" },
            output: { results: [] },
          }),
          toolPart("bash_exec", "output-available", {
            input: { command: "ls" },
            output: "files",
          }),
        ]}
        isStreaming={false}
      />,
    );

    const header = screen.getByRole("button", {
      name: /thought it through, searched the web, ran commands/i,
    });
    expect(header.getAttribute("aria-expanded")).toBe("false");
    expect(getPanel(header)?.getAttribute("aria-hidden")).toBe("true");

    await user.click(header);

    expect(header.getAttribute("aria-expanded")).toBe("true");
    expect(getPanel(header)?.getAttribute("aria-hidden")).toBe("false");
    expect(screen.getByText("Done")).toBeDefined();
    expect(screen.getByText('Searched the web for "copilot"')).toBeDefined();

    await user.click(header);
    expect(header.getAttribute("aria-expanded")).toBe("false");
  });

  it("expands a reasoning row to reveal the thought stream", async () => {
    const user = userEvent.setup();
    render(
      <ToolChain
        parts={[reasoningPart("Compare the options first")]}
        isStreaming={false}
      />,
    );

    await user.click(
      screen.getByRole("button", { name: /thought it through/i }),
    );

    const reasoningRow = screen.getByRole("button", { name: "Thought" });
    expect(reasoningRow.getAttribute("aria-expanded")).toBe("false");

    await user.click(reasoningRow);

    expect(reasoningRow.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("Compare the options first")).toBeDefined();
  });

  it("shows only the sliding window of latest rows while streaming", () => {
    render(
      <ToolChain
        parts={[
          reasoningPart("Compare the options first"),
          toolPart("web_search", "output-available", {
            input: { query: "copilot" },
            output: { results: [] },
          }),
          toolPart("bash_exec", "input-available", {
            input: { command: "ls" },
          }),
        ]}
        isStreaming
      />,
    );

    expect(screen.getAllByText('Running command "ls"…').length).toBeGreaterThan(
      0,
    );
    expect(screen.queryByText("Thought")).toBeNull();
    expect(screen.queryByText("Done")).toBeNull();

    const header = screen.getByRole("button", {
      name: /running command "ls"/i,
    });
    expect(header.getAttribute("aria-expanded")).toBe("true");
  });

  it("keeps a row the user opened on screen when new output pushes it out of the window", async () => {
    const user = userEvent.setup();
    const first = commandPart("call-1", "echo first", "first-output-marker");
    const second = commandPart("call-2", "echo second");

    const { rerender } = render(
      <ToolChain parts={[first, second]} isStreaming />,
    );
    await user.click(getRowToggle(/echo first/i));
    expect(getRowToggle(/echo first/i).getAttribute("aria-expanded")).toBe(
      "true",
    );

    rerender(
      <ToolChain
        parts={[
          first,
          second,
          commandPart("call-3", "echo third"),
          commandPart("call-4", "echo fourth"),
        ]}
        isStreaming
      />,
    );
    // The rows leaving the window go together once their exit animation
    // ends, so the opened row would be gone by now if it weren't kept.
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /echo second/i })).toBeNull(),
    );

    expect(getRowToggle(/echo first/i).getAttribute("aria-expanded")).toBe(
      "true",
    );
    expect(screen.getByText(/first-output-marker/)).toBeDefined();
  });

  it("lets a closed row slide out of the window again", async () => {
    const user = userEvent.setup();
    const first = commandPart("call-1", "echo first");
    const second = commandPart("call-2", "echo second");
    const third = commandPart("call-3", "echo third");

    const { rerender } = render(
      <ToolChain parts={[first, second]} isStreaming />,
    );
    await user.click(getRowToggle(/echo first/i));
    await user.click(getRowToggle(/echo first/i));

    rerender(<ToolChain parts={[first, second, third]} isStreaming />);

    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /echo first/i })).toBeNull(),
    );
  });

  it("lets rows that opened themselves slide out of the window", async () => {
    useCopilotUIStore.setState((state) => ({
      artifactPanel: { ...state.artifactPanel, isOpen: true },
    }));
    const pages = [1, 2, 3, 4, 5, 6].map((n) =>
      toolPart("browser_navigate", "output-available", {
        toolCallId: `call-${n}`,
        input: { url: `https://example.com/${n}` },
        output: { title: `Page ${n}` },
      }),
    );

    const { rerender } = render(
      <ToolChain parts={pages.slice(0, 1)} isStreaming />,
    );
    // Browser steps open themselves while the artifact panel is open.
    expect(getRowToggle(/example\.com\/1/).getAttribute("aria-expanded")).toBe(
      "true",
    );

    // One step at a time, as a stream adds them: each passes through the
    // window and opens itself there.
    for (let shown = 2; shown <= pages.length; shown++) {
      rerender(<ToolChain parts={pages.slice(0, shown)} isStreaming />);
    }

    await waitFor(() =>
      expect(
        screen.queryAllByRole("button", { name: /example\.com\/\d/ }),
      ).toHaveLength(2),
    );
    expect(getRowToggle(/example\.com\/5/).getAttribute("aria-expanded")).toBe(
      "true",
    );
    expect(getRowToggle(/example\.com\/6/).getAttribute("aria-expanded")).toBe(
      "true",
    );
  });

  it("lets an opened row leave the window once a later poll takes over its card", async () => {
    const user = userEvent.setup();
    const result = {
      status: "completed",
      sub_session_id: "sub-1",
      response: "Drafted the post.",
    };
    const delegate = toolPart("run_sub_session", "output-available", {
      toolCallId: "call-delegate",
      input: { prompt: "Draft the launch post" },
      output: result,
    });
    const first = commandPart("call-1", "echo first");

    const { rerender } = render(
      <ToolChain parts={[delegate, first]} isStreaming />,
    );
    await user.click(getRowToggle(/draft the launch post/i));
    expect(
      getRowToggle(/draft the launch post/i).getAttribute("aria-expanded"),
    ).toBe("true");

    rerender(
      <ToolChain
        parts={[
          delegate,
          first,
          toolPart("get_sub_session_result", "output-available", {
            toolCallId: "call-poll",
            input: { sub_session_id: "sub-1" },
            output: result,
          }),
          commandPart("call-2", "echo second"),
        ]}
        isStreaming
      />,
    );

    // The poll's row shows the card now, so the delegate row has nothing to
    // open and no toggle to close it with: it leaves like any other row.
    await waitFor(() =>
      expect(screen.queryByText(/draft the launch post/i)).toBeNull(),
    );
  });

  it("shows a row the user opened still open when the chain brings it back", async () => {
    const user = userEvent.setup();
    const first = commandPart("call-1", "echo first", "first-output-marker");
    const second = commandPart("call-2", "echo second");
    const review = toolPart("run_block", "output-available", {
      output: { type: "review_required", block_name: "Send Email" },
    });

    const { rerender } = render(
      <ToolChain parts={[first, second]} isStreaming />,
    );
    await user.click(getRowToggle(/echo first/i));

    // The stream ends on a step that needs the user, so the collapsed chain
    // shows only that step and the opened row unmounts.
    rerender(<ToolChain parts={[first, second, review]} isStreaming={false} />);
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: /echo first/i })).toBeNull(),
    );

    await user.click(getChainHeader(/review send email/i));

    expect(getRowToggle(/echo first/i).getAttribute("aria-expanded")).toBe(
      "true",
    );
    expect(screen.getByText(/first-output-marker/)).toBeDefined();
  });

  it("streams live reasoning inline without needing a click", () => {
    render(
      <ToolChain
        parts={[
          {
            type: "reasoning",
            text: "Weighing the trade-offs",
            state: "streaming",
          } as MessagePart,
        ]}
        isStreaming
      />,
    );

    expect(screen.getAllByText("Thinking…").length).toBeGreaterThan(0);
    expect(screen.getByText("Weighing the trade-offs")).toBeDefined();
  });

  it("renders the canonical agent name in both the live heading and its row", () => {
    const { container } = render(
      <ToolChain
        parts={[
          toolPart("run_agent", "input-available", {
            title: "Daily briefing",
            input: { library_agent_id: "b71fd24c-7623-4a73-a000-000000000000" },
          }),
        ]}
        isStreaming
      />,
    );

    expect(getChainHeader(/running workflow "Daily briefing"/i)).toBeDefined();
    expect(
      screen.getAllByText('Running workflow "Daily briefing"…'),
    ).toHaveLength(2);
    expect(container.textContent).not.toContain("b71fd24c");
  });

  it("renders the provider icon when the tool output names a provider", async () => {
    const user = userEvent.setup();
    const { container } = render(
      <ToolChain
        parts={[
          toolPart("run_block", "output-available", {
            input: { block_name: "Send Email" },
            output: { provider: "github", ok: true },
          }),
        ]}
        isStreaming={false}
      />,
    );

    await user.click(screen.getByRole("button", { name: /ran blocks/i }));

    const icon = container.querySelector('img[src*="/integrations/github"]');
    expect(icon).not.toBeNull();
  });

  it("auto-expands browser rows while the artifact panel is open", async () => {
    const user = userEvent.setup();
    useCopilotUIStore.setState((state) => ({
      artifactPanel: { ...state.artifactPanel, isOpen: true },
    }));

    render(
      <ToolChain
        parts={[
          toolPart("browser_navigate", "output-available", {
            input: { url: "https://agpt.co" },
            output: { title: "AutoGPT" },
          }),
        ]}
        isStreaming={false}
      />,
    );

    await user.click(screen.getByRole("button", { name: /browsed the web/i }));

    const row = screen.getByRole("button", {
      name: /opened "https:\/\/agpt.co"/i,
    });
    expect(row.getAttribute("aria-expanded")).toBe("true");
  });

  it("surfaces the latest error in the heading and drops the Done step", async () => {
    const user = userEvent.setup();
    render(
      <ToolChain
        parts={[
          toolPart("web_search", "output-error", {
            input: { query: "copilot" },
            errorText: "Rate limited",
          }),
        ]}
        isStreaming={false}
      />,
    );

    expect(screen.getAllByText("Rate limited").length).toBeGreaterThan(0);

    await user.click(screen.getByRole("button", { name: /rate limited/i }));

    expect(screen.queryByText("Done")).toBeNull();
    expect(
      screen.getByText('Failed while searching the web for "copilot"'),
    ).toBeDefined();
  });

  it("keeps action-required rows visible while the chain is collapsed", () => {
    render(
      <ToolChain
        parts={[
          toolPart("web_search", "output-available", {
            input: { query: "copilot" },
            output: { results: [] },
          }),
          toolPart("run_block", "output-available", {
            output: { type: "review_required", block_name: "Send Email" },
          }),
        ]}
        isStreaming={false}
      />,
    );

    const header = getChainHeader(/review send email/i);
    expect(getPanel(header)?.getAttribute("aria-hidden")).toBe("false");

    expect(screen.getAllByText("Review Send Email").length).toBeGreaterThan(1);
    expect(screen.queryByText('Searched the web for "copilot"')).toBeNull();
    expect(screen.getByText("Send Email")).toBeDefined();
  });

  // A live row mounts before its output exists, so "needs you" is only known
  // on a later render — the reveal has to react to it, not read it once.
  it("reveals an action row when its output arrives mid-stream", () => {
    const pending = toolPart("run_block", "input-available");
    const { rerender } = render(
      <ToolChain parts={[pending]} isStreaming={true} />,
    );

    rerender(
      <ToolChain
        parts={[
          toolPart("run_block", "output-available", {
            output: { type: "review_required", block_name: "Send Email" },
          }),
        ]}
        isStreaming={true}
      />,
    );

    expect(
      getRowToggle(/review send email/i).getAttribute("aria-expanded"),
    ).toBe("true");
  });

  it("sends answered questions and dismisses the card", async () => {
    const user = userEvent.setup();
    const pending: PendingQuestions = {
      dockId: "m1:call-ask_question",
      callIds: ["call-ask_question"],
      questions: [
        { question: "Which region?", keyword: "region", example: "Europe" },
      ],
    };

    render(
      <CopilotChatActionsProvider onSend={onSend}>
        <PendingQuestionsContext.Provider value={pending}>
          <ToolChain
            parts={[
              toolPart("ask_question", "output-available", {
                output: {
                  type: "agent_builder_clarification_needed",
                  questions: pending.questions,
                },
              }),
            ]}
            isStreaming={false}
          />
        </PendingQuestionsContext.Provider>
      </CopilotChatActionsProvider>,
    );

    expect(screen.getByText("Answer a few questions")).toBeDefined();
    expect(screen.getByText("Which region?")).toBeDefined();

    const submit = screen.getByRole("button", { name: "Send answers" });
    expect(submit.hasAttribute("disabled")).toBe(true);

    await user.type(
      screen.getByPlaceholderText("e.g. Europe"),
      "Western Europe",
    );
    expect(submit.hasAttribute("disabled")).toBe(false);

    await user.click(submit);

    expect(onSend).toHaveBeenCalledTimes(1);
    expect(onSend).toHaveBeenCalledWith(
      "**Here are my answers:**\n\n> Which region?\n\nWestern Europe\n\nPlease proceed.",
    );
    await waitFor(() => {
      expect(screen.queryByText("Answer a few questions")).toBeNull();
    });
  });

  // Two ask_question calls in one message are one card. Each lifted row used
  // to host its own form, so Skip dismissed one copy and the other brought the
  // card straight back.
  it("skips the questions of every ask_question call in the message", async () => {
    const user = userEvent.setup();
    const questions = [
      { question: "Which region?", keyword: "region" },
      { question: "Which plan?", keyword: "plan" },
    ];
    const askPart = (callId: string, index: number) =>
      toolPart("ask_question", "output-available", {
        toolCallId: callId,
        output: {
          type: "agent_builder_clarification_needed",
          questions: [questions[index]],
        },
      });
    const pending: PendingQuestions = {
      dockId: "m1:ask-a+ask-b",
      callIds: ["ask-a", "ask-b"],
      questions,
    };

    render(
      <PendingQuestionsContext.Provider value={pending}>
        <ToolChain
          parts={[askPart("ask-a", 0), askPart("ask-b", 1)]}
          isStreaming={false}
        />
      </PendingQuestionsContext.Provider>,
    );

    expect(screen.getAllByText("Answer a few questions")).toHaveLength(1);

    await user.click(screen.getByRole("button", { name: "Skip" }));

    await waitFor(() =>
      expect(screen.queryByText("Answer a few questions")).toBeNull(),
    );
    await new Promise((resolve) => setTimeout(resolve, 300));
    expect(screen.queryByText("Answer a few questions")).toBeNull();
  });

  it("keeps the caret where the user is editing an answer", async () => {
    // The answer used to reach the field one render late, and React writing
    // the old value back in between threw the caret to the end and broke
    // IME input (Japanese "nihongo" came out as "nいhおnngお").
    const user = userEvent.setup();
    const pending: PendingQuestions = {
      dockId: "m1:call-ask_question",
      callIds: ["call-ask_question"],
      questions: [
        { question: "Which region?", keyword: "region", example: "Europe" },
      ],
    };

    render(
      <CopilotChatActionsProvider onSend={onSend}>
        <PendingQuestionsContext.Provider value={pending}>
          <ToolChain
            parts={[
              toolPart("ask_question", "output-available", {
                output: {
                  type: "agent_builder_clarification_needed",
                  questions: pending.questions,
                },
              }),
            ]}
            isStreaming={false}
          />
        </PendingQuestionsContext.Provider>
      </CopilotChatActionsProvider>,
    );

    const field = screen.getByPlaceholderText(
      "e.g. Europe",
    ) as HTMLTextAreaElement;
    await user.type(field, "Wstern");
    await expectTypingKept(field, "e", 1);
    await expectTypingKept(field, " 日本語");
  });

  it("keeps an answered question and its answer on screen once the chain settles", () => {
    render(
      <AnsweredQuestionsContext.Provider
        value={
          new Map([["call-ask_question", new Map([["region", "Europe"]])]])
        }
      >
        <ToolChain
          parts={[
            toolPart("web_search", "output-available", {
              input: { query: "regions" },
              output: { results: [] },
            }),
            toolPart("ask_question", "output-available", {
              output: {
                type: "agent_builder_clarification_needed",
                questions: [
                  {
                    question: "Which region?",
                    keyword: "region",
                    options: ["Europe", "Asia"],
                  },
                ],
              },
            }),
          ]}
          isStreaming={false}
        />
      </AnsweredQuestionsContext.Provider>,
    );

    // The chain is collapsed, yet the question and the answer stay visible.
    expect(
      getChainHeader(/searched the web/i).getAttribute("aria-expanded"),
    ).toBe("false");
    expect(screen.getByText("Which region?")).toBeDefined();
    expect(screen.getByText("Europe")).toBeDefined();
  });

  it("reports a rejected send without bringing the card back", async () => {
    const user = userEvent.setup();
    onSend.mockRejectedValueOnce(new Error("boom"));
    const pending: PendingQuestions = {
      dockId: "m1:call-ask_question",
      callIds: ["call-ask_question"],
      questions: [
        { question: "Which region?", keyword: "region", example: "Europe" },
      ],
    };

    render(
      <CopilotChatActionsProvider onSend={onSend}>
        <PendingQuestionsContext.Provider value={pending}>
          <ToolChain
            parts={[
              toolPart("ask_question", "output-available", {
                output: {
                  type: "agent_builder_clarification_needed",
                  questions: pending.questions,
                },
              }),
            ]}
            isStreaming={false}
          />
        </PendingQuestionsContext.Provider>
      </CopilotChatActionsProvider>,
    );

    await user.type(
      screen.getByPlaceholderText("e.g. Europe"),
      "Western Europe",
    );
    await user.click(screen.getByRole("button", { name: "Send answers" }));

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Couldn't send message",
          description:
            "boom — it is still in the thread, use Retry to send it again.",
          variant: "destructive",
        }),
      ),
    );
    expect(screen.queryByText("Answer a few questions")).toBeNull();
  });

  it("explains a GitHub connect the offline shell turned down", async () => {
    const user = userEvent.setup();
    const explanation =
      "This shell has no network access, so signing in to GitHub won't let it reach your repository. Use a Local PC chat with GitHub access or ask your administrator to enable a cloud sandbox.";
    render(
      <ToolChain
        parts={[
          toolPart("connect_integration", "output-available", {
            input: { provider: "github", for_shell: true },
            output: {
              type: "no_results",
              message: explanation,
              suggestions: [
                "Use a Local PC chat with GitHub access",
                "Ask your administrator to enable a cloud sandbox",
              ],
              name: "shell_without_network",
              session_id: "s1",
            },
          }),
        ]}
        isStreaming={false}
      />,
    );

    await user.click(getChainHeader(/didn't connect github/i));
    await user.click(getRowToggle(/didn't connect github/i));

    expect(screen.getByText(explanation)).toBeDefined();
    expect(document.body.textContent).not.toMatch(/connected/i);
    expect(screen.queryByText("Suggestions")).toBeNull();
    expect(document.body.textContent).not.toContain("shell_without_network");
  });

  it("offers a Proceed step for confirm-only setup cards", async () => {
    const user = userEvent.setup();
    render(
      <ToolChain
        parts={[
          toolPart("connect_integration", "output-available", {
            output: {
              type: "setup_requirements",
              setup_info: { agent_name: "GitHub" },
            },
          }),
        ]}
        isStreaming={false}
      />,
    );

    expect(screen.getByText("setup-card-GitHub")).toBeDefined();
    expect(screen.getByText("Everything's filled in")).toBeDefined();

    const proceed = screen.getByRole("button", { name: "Proceed" });
    expect(proceed.hasAttribute("disabled")).toBe(false);

    await user.click(proceed);

    expect(onSend).toHaveBeenCalledWith("Connected GitHub. Please continue.");
  });

  // SECRT-3135: two copies of one card were mounted at once (a row animating
  // out beside its lifted copy) and the leaving copy's cleanup deleted the
  // entry by its card id, taking the staying copy's card with it.
  it("keeps a card while another copy of it unmounts", async () => {
    const setupPart = (callId: string) =>
      toolPart("connect_integration", "output-available", {
        toolCallId: callId,
        output: {
          type: "setup_requirements",
          setup_info: { agent_name: "GitHub" },
        },
      });
    const { rerender } = render(
      <ToolChain
        parts={[setupPart("call-a"), setupPart("call-b")]}
        isStreaming={false}
      />,
    );
    expect(screen.getAllByText("setup-card-GitHub")).toHaveLength(2);

    rerender(<ToolChain parts={[setupPart("call-b")]} isStreaming={false} />);

    await waitFor(() =>
      expect(screen.getAllByText("setup-card-GitHub")).toHaveLength(1),
    );
    expect(screen.getByText("Everything's filled in")).toBeDefined();
    expect(screen.getByRole("button", { name: "Proceed" })).toBeDefined();
  });

  it("disables Proceed until every registered card is ready", () => {
    render(
      <ToolChain
        parts={[
          toolPart("connect_integration", "output-available", {
            output: {
              type: "setup_requirements",
              setup_info: { agent_name: "NotReady" },
            },
          }),
        ]}
        isStreaming={false}
      />,
    );

    expect(
      screen.getByText("Complete the steps above to continue"),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Proceed" }).hasAttribute("disabled"),
    ).toBe(true);
    expect(onSend).not.toHaveBeenCalled();
  });

  it("sends nothing when ready cards produce no message", async () => {
    const user = userEvent.setup();
    render(
      <ToolChain
        parts={[
          toolPart("connect_integration", "output-available", {
            output: {
              type: "setup_requirements",
              setup_info: { agent_name: "Silent" },
            },
          }),
        ]}
        isStreaming={false}
      />,
    );

    await user.click(screen.getByRole("button", { name: "Proceed" }));

    expect(onSend).not.toHaveBeenCalled();
  });

  it("offers no confirm-only step on a card in an earlier answer", () => {
    render(
      <ToolChain
        parts={[
          toolPart("connect_integration", "output-available", {
            output: {
              type: "setup_requirements",
              setup_info: { agent_name: "GitHub" },
            },
          }),
        ]}
        isStreaming={false}
        isLatestAnswer={false}
      />,
    );

    // The card has registered by now: in the newest answer this same render
    // shows the step.
    expect(screen.getByText("setup-card-GitHub")).toBeDefined();
    expect(screen.queryByText("Everything's filled in")).toBeNull();
    expect(screen.queryByRole("button", { name: "Proceed" })).toBeNull();
  });

  // A question is pending by its own rule, so answering it is never held back
  // by the answer it sits in. The earlier answer's other cards still send
  // nothing, so their lines stay out of the reply.
  it("sends a pending question's answers from a chain in an earlier answer", async () => {
    const user = userEvent.setup();
    const pending: PendingQuestions = {
      dockId: "m1:call-ask_question",
      callIds: ["call-ask_question"],
      questions: [
        { question: "Which region?", keyword: "region", example: "Europe" },
      ],
    };

    render(
      <PendingQuestionsContext.Provider value={pending}>
        <ToolChain
          parts={[
            toolPart("connect_integration", "output-available", {
              output: {
                type: "setup_requirements",
                setup_info: { agent_name: "GitHub" },
              },
            }),
            toolPart("ask_question", "output-available", {
              output: {
                type: "agent_builder_clarification_needed",
                questions: pending.questions,
              },
            }),
          ]}
          isStreaming={false}
          isLatestAnswer={false}
        />
      </PendingQuestionsContext.Provider>,
    );

    await user.type(
      screen.getByPlaceholderText("e.g. Europe"),
      "Western Europe",
    );
    await user.click(screen.getByRole("button", { name: "Send answers" }));

    await waitFor(() => expect(onSend).toHaveBeenCalledOnce());
    expect(onSend).toHaveBeenCalledWith(
      "**Here are my answers:**\n\n> Which region?\n\nWestern Europe\n\nPlease proceed.",
    );
  });
});

// ToolChain sends the chain's follow-up turn itself, so it needs the actions
// provider its production parents always supply.
const onSend = vi.fn();

function render(ui: React.ReactElement) {
  const { rerender, ...rest } = baseRender(
    <CopilotChatActionsProvider onSend={onSend}>
      {ui}
    </CopilotChatActionsProvider>,
  );
  return {
    ...rest,
    rerender: (next: React.ReactElement) =>
      rerender(
        <CopilotChatActionsProvider onSend={onSend}>
          {next}
        </CopilotChatActionsProvider>,
      ),
  };
}
