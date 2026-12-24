import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { server } from "@/mocks/mock-server";
import {
  getGetV1ListUserApiKeysMockHandler,
  getPostV1CreateNewApiKeyMockHandler200,
  getPostV1CreateNewApiKeyMockHandler422,
  getPostV1CreateNewApiKeyResponseMock200,
} from "@/app/api/__generated__/endpoints/api-keys/api-keys.msw";
import { useOrgTeamStore } from "@/services/org-team/store";

import { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";

import SettingsApiKeysPage from "../page";

const toastSpy = vi.fn();

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return {
    ...actual,
    toast: (...args: Parameters<typeof actual.toast>) => toastSpy(...args),
  };
});

function openCreateDialog() {
  const createButtons = screen.getAllByRole("button", {
    name: /^create key$/i,
  });
  fireEvent.click(createButtons[0]);
}

describe("SettingsApiKeysPage - create flow", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    window.localStorage.clear();
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: true,
    });
  });

  test("opens the create dialog with a form when Create Key is clicked", async () => {
    server.use(getGetV1ListUserApiKeysMockHandler([]));

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/create api key/i)).toBeDefined();
    expect(within(dialog).getByLabelText(/^name$/i)).toBeDefined();
    expect(within(dialog).getByLabelText(/description/i)).toBeDefined();
    expect(within(dialog).getByText(/permissions/i)).toBeDefined();
  });

  test("tells the user a key never adds access their own account lacks", async () => {
    server.use(getGetV1ListUserApiKeysMockHandler([]));

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();
    const dialog = await screen.findByRole("dialog");

    expect(
      within(dialog).getByRole("group", {
        name: "Permissions",
        description:
          "A key can only do what your own account is allowed to do in this organization. Ticking a permission never adds access you don’t already have.",
      }),
    ).toBeDefined();
  });

  test("lists every permission once, under the API version that checks it, except the OAuth-only one", async () => {
    server.use(getGetV1ListUserApiKeysMockHandler([]));

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();
    const dialog = await screen.findByRole("dialog");

    const groups = [
      "API v2",
      "API v1 and v2",
      "API v1 only (stops working 2027-02-01)",
    ].map((name) => within(dialog).getByRole("group", { name }));
    const listed = groups.flatMap((group) =>
      within(group)
        .getAllByRole("checkbox")
        .map((box) => box.getAttribute("aria-labelledby")),
    );

    // Only the Local PC companion's OAuth token can carry it; an API key
    // with it would do nothing.
    expect(listed.sort()).toEqual(
      Object.values(APIKeyPermission)
        .filter((permission) => permission !== "CONNECT_LOCAL_EXECUTOR")
        .map((permission) => `api-key-scope-${permission}`)
        .sort(),
    );
    expect(
      within(groups[0]).getByRole("checkbox", { name: "Run Agent" }),
    ).toBeDefined();
    expect(
      within(groups[0]).getByText("Run workflows from your library"),
    ).toBeDefined();
    expect(
      within(groups[2]).getByRole("checkbox", { name: "Execute Graph" }),
    ).toBeDefined();
  });

  test("toggling a permission off re-disables the submit button", async () => {
    server.use(getGetV1ListUserApiKeysMockHandler([]));

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();
    const dialog = await screen.findByRole("dialog");

    fireEvent.change(within(dialog).getByLabelText(/^name$/i), {
      target: { value: "Toggle Key" },
    });
    const checkbox = within(dialog).getByRole("checkbox", {
      name: /execute graph/i,
    });

    fireEvent.click(checkbox);
    const submit = within(dialog).getByRole("button", {
      name: /create key/i,
    }) as HTMLButtonElement;
    await waitFor(() => {
      expect(submit.disabled).toBe(false);
    });

    fireEvent.click(checkbox);
    await waitFor(() => {
      expect(submit.disabled).toBe(true);
    });
  });

  test("disables submit until the form is valid", async () => {
    server.use(getGetV1ListUserApiKeysMockHandler([]));

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();
    const dialog = await screen.findByRole("dialog");

    const submit = within(dialog).getByRole("button", { name: /create key/i });
    expect((submit as HTMLButtonElement).disabled).toBe(true);

    fireEvent.change(within(dialog).getByLabelText(/^name$/i), {
      target: { value: "Integration Test Key" },
    });
    // Still invalid — no permission picked yet.
    await waitFor(() => {
      expect((submit as HTMLButtonElement).disabled).toBe(true);
    });

    fireEvent.click(
      within(dialog).getByRole("checkbox", { name: /execute graph/i }),
    );

    await waitFor(() => {
      expect((submit as HTMLButtonElement).disabled).toBe(false);
    });
  });

  test("submits successfully and switches to the success view with plain text key", async () => {
    const plain = "plain-secret-key-abc123";
    server.use(
      getGetV1ListUserApiKeysMockHandler([]),
      getPostV1CreateNewApiKeyMockHandler200(
        getPostV1CreateNewApiKeyResponseMock200({ plain_text_key: plain }),
      ),
    );

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();
    const dialog = await screen.findByRole("dialog");

    fireEvent.change(within(dialog).getByLabelText(/^name$/i), {
      target: { value: "My New Key" },
    });
    fireEvent.click(
      within(dialog).getByRole("checkbox", { name: /execute graph/i }),
    );

    const submit = within(dialog).getByRole("button", {
      name: /create key/i,
    }) as HTMLButtonElement;
    await waitFor(() => {
      expect(submit.disabled).toBe(false);
    });
    fireEvent.click(submit);

    expect(await screen.findByText(/your new api key/i)).toBeDefined();
    expect(await screen.findByText(plain)).toBeDefined();
    expect(
      within(dialog).getAllByRole("button", { name: /^close$/i }).length,
    ).toBeGreaterThan(0);
  });

  test("dismisses the dialog via the header Close button when not submitting", async () => {
    server.use(getGetV1ListUserApiKeysMockHandler([]));

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();
    const dialog = await screen.findByRole("dialog");

    fireEvent.click(within(dialog).getByRole("button", { name: /^close$/i }));

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });
  });

  test("keeps the form open when the API returns 422", async () => {
    server.use(
      getGetV1ListUserApiKeysMockHandler([]),
      getPostV1CreateNewApiKeyMockHandler422(),
    );

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();
    const dialog = await screen.findByRole("dialog");

    fireEvent.change(within(dialog).getByLabelText(/^name$/i), {
      target: { value: "Should Fail" },
    });
    fireEvent.click(
      within(dialog).getByRole("checkbox", { name: /execute graph/i }),
    );

    const submit = within(dialog).getByRole("button", {
      name: /create key/i,
    }) as HTMLButtonElement;
    await waitFor(() => {
      expect(submit.disabled).toBe(false);
    });
    fireEvent.click(submit);

    // No transition to the success view — form inputs remain mounted.
    await waitFor(() => {
      expect(within(dialog).getByLabelText(/^name$/i)).toBeDefined();
    });
    expect(screen.queryByText(/your new api key/i)).toBeNull();
  });

  test("reopening the dialog after a successful create resets the form", async () => {
    server.use(
      getGetV1ListUserApiKeysMockHandler([]),
      getPostV1CreateNewApiKeyMockHandler200(
        getPostV1CreateNewApiKeyResponseMock200({
          plain_text_key: "reset-me",
        }),
      ),
    );

    render(<SettingsApiKeysPage />);
    await screen.findByText(/no api key found/i);

    openCreateDialog();
    let dialog = await screen.findByRole("dialog");

    fireEvent.change(within(dialog).getByLabelText(/^name$/i), {
      target: { value: "First Key" },
    });
    fireEvent.click(
      within(dialog).getByRole("checkbox", { name: /execute graph/i }),
    );

    const submit = within(dialog).getByRole("button", {
      name: /create key/i,
    }) as HTMLButtonElement;
    await waitFor(() => {
      expect(submit.disabled).toBe(false);
    });
    fireEvent.click(submit);

    await screen.findByText("reset-me");
    const closeButtons = within(dialog).getAllByRole("button", {
      name: /^close$/i,
    });
    fireEvent.click(closeButtons[closeButtons.length - 1]);

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });

    openCreateDialog();
    dialog = await screen.findByRole("dialog");

    const nameInput = within(dialog).getByLabelText(
      /^name$/i,
    ) as HTMLInputElement;
    expect(nameInput.value).toBe("");
    expect(within(dialog).queryByText(/your new api key/i)).toBeNull();
  });

  describe("success view", () => {
    const plain = "sk-super-secret-1234567890";
    const originalClipboard = Object.getOwnPropertyDescriptor(
      globalThis.navigator,
      "clipboard",
    );
    let writeTextSpy: ReturnType<typeof vi.fn>;

    async function submitUntilSuccessView() {
      server.use(
        getGetV1ListUserApiKeysMockHandler([]),
        getPostV1CreateNewApiKeyMockHandler200(
          getPostV1CreateNewApiKeyResponseMock200({ plain_text_key: plain }),
        ),
      );
      render(<SettingsApiKeysPage />);
      await screen.findByText(/no api key found/i);

      openCreateDialog();
      const dialog = await screen.findByRole("dialog");
      fireEvent.change(within(dialog).getByLabelText(/^name$/i), {
        target: { value: "Copyable Key" },
      });
      fireEvent.click(
        within(dialog).getByRole("checkbox", { name: /execute graph/i }),
      );
      const submit = within(dialog).getByRole("button", {
        name: /create key/i,
      }) as HTMLButtonElement;
      await waitFor(() => {
        expect(submit.disabled).toBe(false);
      });
      fireEvent.click(submit);
      await screen.findByText(plain);
      return dialog;
    }

    function installClipboard(writeText: ReturnType<typeof vi.fn>) {
      Object.defineProperty(globalThis.navigator, "clipboard", {
        configurable: true,
        value: { writeText },
      });
    }

    afterEach(() => {
      if (originalClipboard) {
        Object.defineProperty(
          globalThis.navigator,
          "clipboard",
          originalClipboard,
        );
      } else {
        // @ts-expect-error — ensure a missing clipboard stays missing across tests
        delete globalThis.navigator.clipboard;
      }
    });

    test("copies the plaintext key and shows a success toast when Copy is clicked", async () => {
      writeTextSpy = vi.fn().mockResolvedValue(undefined);
      installClipboard(writeTextSpy);

      const dialog = await submitUntilSuccessView();

      fireEvent.click(within(dialog).getByRole("button", { name: /^copy$/i }));

      await waitFor(() => {
        expect(writeTextSpy).toHaveBeenCalledWith(plain);
      });
      await waitFor(() => {
        expect(toastSpy).toHaveBeenCalledWith(
          expect.objectContaining({
            title: "Copied to clipboard",
            variant: "success",
          }),
        );
      });
    });

    test("keeps the plaintext key out of session replays", async () => {
      await submitUntilSuccessView();

      expect(screen.getByText(plain).closest(".ph-no-capture")).not.toBeNull();
    });

    test("shows a destructive toast when the clipboard write fails", async () => {
      writeTextSpy = vi.fn().mockRejectedValue(new Error("denied"));
      installClipboard(writeTextSpy);

      const dialog = await submitUntilSuccessView();

      fireEvent.click(within(dialog).getByRole("button", { name: /^copy$/i }));

      await waitFor(() => {
        expect(toastSpy).toHaveBeenCalledWith(
          expect.objectContaining({
            title: "Could not copy to clipboard",
            variant: "destructive",
          }),
        );
      });
    });
  });
});
