import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import {
  accounts,
  answers,
  findDialog,
  ORGANIZATION,
  press,
  SETUP,
  type,
  waiting,
  expectPrivate,
} from "./setups";

const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({ toast: expectPrivate(mockToast) }),
}));

const ACCESS = "*/api/admin/org-access";
const KAI = grant("kai", "Kai Moreno", "Testing team pages");
const MIRA = grant("mira", "Mira Sato", "Demo");

function grant(
  id: string,
  name: string | null,
  note: string | null,
  owned: string[] = [],
) {
  return {
    user_id: id,
    email: `${id}@agpt.test`,
    name,
    granted_at: "2026-12-08T10:00:00Z",
    granted_by_user_id: "admin-1",
    granted_by_email: "dana@agpt.test",
    note,
    owned_organizations: owned.map((org_name) => ({
      org_id: `org-${org_name}`,
      org_name,
      has_plan: false,
    })),
  };
}

function org(name: string, owner: string, hasPlan = false) {
  return {
    ...ORGANIZATION,
    org_id: `org-${name}`,
    name,
    owner_user_id: owner,
    plan: hasPlan
      ? {
          tier: "PRO",
          seats: 2,
          status: "canceled",
          in_effect: false,
          ends_at: null,
          note: null,
          updated_at: "2026-12-08T10:00:00Z",
        }
      : null,
  };
}

/** Answers with these accounts, 200 to a page as the page asks. */
function serve(grants: () => (typeof KAI)[], setups: (typeof SETUP)[] = []) {
  const asked: string[] = [];
  waiting(() => setups);
  server.use(
    http.get(ACCESS, ({ request }) => {
      const { search, searchParams } = new URL(request.url);
      asked.push(search);
      const page = Number(searchParams.get("page"));
      return HttpResponse.json({
        grants: grants().slice((page - 1) * 200, page * 200),
        total: grants().length,
        page,
        page_size: 200,
      });
    }),
  );
  return asked;
}

function status(owned: { name: string; enabled: boolean }[] = [], rest = {}) {
  return {
    user_id: "mira",
    email: MIRA.email,
    grant: null as typeof MIRA | null,
    inherited_from: [],
    owned_organizations: owned.map(({ name, enabled }) => ({
      org_id: `org-${name}`,
      org_name: name,
      enabled,
    })),
    setup_keeps_waiting: false,
    has_access: false,
    ...rest,
  };
}

async function openNoPlan() {
  accounts();
  render(<TeamCustomers />);
  await screen.findByRole("tab", { name: /^All \d/ });
  fireEvent.mouseDown(screen.getByRole("tab", { name: "No plan" }), {
    button: 0,
  });
}

beforeEach(() => {
  mockToast.mockReset();
});

describe("The tab No plan", () => {
  it("lists the accounts that the server says have no plan, once it is opened", async () => {
    const asked = serve(() => [
      KAI,
      grant("mira", "Mira Sato", "Demo", ["Oakline", "Birch"]),
    ]);
    await openNoPlan();

    await screen.findByRole("tab", { name: "No plan 2" });
    const rows = screen.getAllByTestId("no-plan-row");
    expect(rows).toHaveLength(2);
    const [kai, mira] = rows.map((row) => within(row));
    expect(kai.getByText("Kai Moreno")).toBeDefined();
    expect(kai.getAllByText("No organization yet")).not.toHaveLength(0);
    expect(kai.getAllByText("Testing team pages")).not.toHaveLength(0);
    expect(kai.getByText("Dec 8, 2026")).toBeDefined();
    // Under the reason, where the columns have no room.
    expect(kai.getByText("On since Dec 8, 2026")).toBeDefined();
    expect(mira.getAllByText("Owns Oakline, Birch, no plan")).not.toHaveLength(
      0,
    );
    expect(asked).toEqual(["?without_plan=true&page=1&page_size=200"]);
  });

  it("keeps the focus on the tab when its count arrives", async () => {
    serve(() => [KAI]);
    await openNoPlan();
    const tab = screen.getByRole("tab", { name: "No plan" });
    tab.focus();

    await screen.findByRole("tab", { name: "No plan 1" });
    expect(document.activeElement).toBe(tab);
  });

  it("asks for no account before it is opened", async () => {
    const asked = serve(() => [KAI]);
    render(<TeamCustomers />);
    await screen.findByRole("tab", { name: "All 0" });

    expect(screen.getByRole("tab", { name: "No plan" })).toBeDefined();
    expect(asked).toEqual([]);
  });

  it("counts and searches all of them, and sends the search nowhere", async () => {
    const many = Array.from({ length: 200 }, (_, index) =>
      grant(`a${index}`, null, null),
    );
    const asked = serve(() => [...many, MIRA]);
    await openNoPlan();
    await screen.findByRole("tab", { name: "No plan 201" });
    const search = screen.getByPlaceholderText("Find a company");
    fireEvent.change(search, { target: { value: MIRA.email } });

    await waitFor(() =>
      expect(screen.getAllByTestId("no-plan-row")).toHaveLength(1),
    );
    expect(screen.getByText("Mira Sato")).toBeDefined();
    fireEvent.change(search, { target: { value: "nobody" } });
    expect(await screen.findByText("No account matches that.")).toBeDefined();
    expect(asked).toEqual([
      "?without_plan=true&page=1&page_size=200",
      "?without_plan=true&page=2&page_size=200",
    ]);
  });

  it("reads them again when one leaves the list meanwhile, and says so when that goes on", async () => {
    let isMoving = true;
    let all = Array.from({ length: 201 }, (_, index) =>
      grant(`a${index}`, null, null),
    );
    serve(() => all);
    server.use(
      http.get(ACCESS, ({ request }) => {
        const page = Number(new URL(request.url).searchParams.get("page"));
        const answer = {
          grants: all.slice((page - 1) * 200, page * 200),
          total: all.length,
          page,
          page_size: 200,
        };
        // The first one leaves, so the 201st comes onto the page read already.
        if (page === 1 && isMoving) {
          all = [...all.slice(1), all[0]];
          answer.total += 1;
        }
        return HttpResponse.json(answer);
      }),
    );
    await openNoPlan();
    const sentence =
      "The list changed while it loaded, so an account may be missing.";
    const row = (await screen.findByText(sentence)).closest("li");
    expect(screen.getByRole("tab", { name: "No plan" })).toBeDefined();
    expect(screen.getAllByTestId("no-plan-row")).toHaveLength(25);
    isMoving = false;
    fireEvent.click(within(row as HTMLElement).getByRole("button"));

    expect(
      await screen.findByRole("tab", { name: "No plan 201" }),
    ).toBeDefined();
    expect(screen.queryByText(sentence)).toBeNull();
  });

  it("says when there is none, and when they couldn't be loaded", async () => {
    let isDown = true;
    serve(() => []);
    server.use(
      http.get(ACCESS, () =>
        isDown
          ? HttpResponse.json({}, { status: 500 })
          : HttpResponse.json({
              grants: [],
              total: 0,
              page: 1,
              page_size: 200,
            }),
      ),
    );
    await openNoPlan();
    const failed = await screen.findByText("Couldn't load the accounts.");
    isDown = false;
    fireEvent.click(
      within(failed.closest("li") as HTMLElement).getByRole("button"),
    );

    expect(
      await screen.findByText("No account is on without a plan."),
    ).toBeDefined();
    expect(screen.queryByText(/^Organizations are on for these/)).toBeNull();
    expect(
      screen.getByRole("button", { name: "Turn on without a plan…" }),
    ).toBeDefined();
  });

  it("sets an account's plan up with its address filled in", async () => {
    serve(() => [KAI]);
    await openNoPlan();
    const row = within(await screen.findByTestId("no-plan-row"));
    fireEvent.click(
      row.getAllByRole("button", { name: "Set up their plan" })[0],
    );

    const panel = await findDialog("Set up a customer");
    expect(panel.getByLabelText("Buyer's email")).toHaveProperty(
      "value",
      KAI.email,
    );
  });

  it("turns an account off after saying what goes with it", async () => {
    let isOn = true;
    serve(() => (isOn ? [MIRA] : []));
    server.use(
      http.get(`${ACCESS}/users/mira`, () =>
        HttpResponse.json(
          status([
            { name: "Oakline", enabled: true },
            { name: "Old", enabled: false },
          ]),
        ),
      ),
      http.delete(`${ACCESS}/users/mira`, () => {
        isOn = false;
        return HttpResponse.json(status([], { setup_keeps_waiting: true }));
      }),
    );
    await openNoPlan();
    press(within(await screen.findByTestId("no-plan-row")), "Turn off");
    const dialog = await findDialog("Turn organizations off for this account?");
    expect(dialog.getByText(MIRA.email)).toBeDefined();
    // Not before it is known what goes with it.
    expect(dialog.getByRole("button", { name: "Turn off" })).toHaveProperty(
      "disabled",
      true,
    );
    expect(
      await dialog.findByText(
        "This also turns off the team organization they own: Oakline. Organizations they only belong to stay on.",
      ),
    ).toBeDefined();
    press(dialog, "Turn off");

    expect(
      await screen.findByText("No account is on without a plan."),
    ).toBeDefined();
    expect(mockToast).toHaveBeenCalledWith({
      title: `Organizations are off for ${MIRA.email}`,
      description:
        "A customer setup is still waiting for this address and starts once they verify it. To stop it too, cancel it under Waiting in Team customers.",
      variant: "success",
    });
  });
});

describe("Turning an account off", () => {
  it.each([
    [
      [
        { name: "Oakline", enabled: true },
        { name: "Birch", enabled: true },
      ],
      "This also turns off the team organizations they own: Oakline, Birch. Organizations they only belong to stay on.",
    ],
    [
      [{ name: "Oakline", enabled: false }],
      "They own no team organization that is on.",
    ],
  ])("says how many of theirs go off with it", async (owned, sentence) => {
    serve(() => [MIRA]);
    server.use(
      http.get(`${ACCESS}/users/mira`, () => HttpResponse.json(status(owned))),
    );
    await openNoPlan();
    press(within(await screen.findByTestId("no-plan-row")), "Turn off");
    const dialog = await findDialog("Turn organizations off for this account?");

    expect(await dialog.findByText(sentence)).toBeDefined();
  });
});

describe("An account that is off and has organizations another way", () => {
  it.each([
    [false, "Admin > Users shows how it is now."],
    [
      true,
      "Admin > Users shows how it is now. A customer setup is still waiting for this address and starts once they verify it. To stop it too, cancel it under Waiting in Team customers.",
    ],
  ])(
    "is said to be on again when somebody turned it on meanwhile (a setup waits: %s)",
    async (setup_keeps_waiting, text) => {
      serve(() => [MIRA]);
      server.use(
        http.get(`${ACCESS}/users/mira`, () => HttpResponse.json(status())),
        http.delete(`${ACCESS}/users/mira`, () =>
          HttpResponse.json(
            status([], { grant: MIRA, has_access: true, setup_keeps_waiting }),
          ),
        ),
      );
      await openNoPlan();
      press(within(await screen.findByTestId("no-plan-row")), "Turn off");
      const dialog = await findDialog(
        "Turn organizations off for this account?",
      );
      await dialog.findByText("They own no team organization that is on.");
      press(dialog, "Turn off");

      await waitFor(() =>
        expect(mockToast).toHaveBeenCalledWith(
          expect.objectContaining({
            title: `Organizations were turned off for ${MIRA.email}, but somebody turned them on again meanwhile.`,
            duration: 10_000,
            variant: "success",
          }),
        ),
      );
      const { description } = mockToast.mock.lastCall?.[0];
      const message = render(<p>{description}</p>).container;
      expect(message.textContent).toBe(text);
      expect(within(message).getByRole("link").getAttribute("href")).toBe(
        "/admin/users?user=mira",
      );
    },
  );

  function through(...names: string[]) {
    return names.map((org_name) => ({
      org_id: `org-${org_name}`,
      org_name,
      via: "membership",
    }));
  }

  it.each([
    [through("Birch"), false, "Birch", "Their own access is off."],
    [
      through("Birch", "Cedar"),
      false,
      "Birch and Cedar",
      "Their own access is off.",
    ],
    [
      through("Birch", "Cedar", "Elm"),
      true,
      "Birch and 2 others",
      "Their own access is off. A customer setup is still waiting for this address and starts once they verify it. To stop it too, cancel it under Waiting in Team customers.",
    ],
  ])(
    "isn't said to have none",
    async (inherited_from, isWaiting, names, description) => {
      serve(() => [MIRA]);
      server.use(
        http.get(`${ACCESS}/users/mira`, () => HttpResponse.json(status())),
        http.delete(`${ACCESS}/users/mira`, () =>
          HttpResponse.json(
            status([], {
              inherited_from,
              has_access: true,
              setup_keeps_waiting: isWaiting,
            }),
          ),
        ),
      );
      await openNoPlan();
      press(within(await screen.findByTestId("no-plan-row")), "Turn off");
      const dialog = await findDialog(
        "Turn organizations off for this account?",
      );
      await dialog.findByText("They own no team organization that is on.");
      press(dialog, "Turn off");

      await waitFor(() =>
        expect(mockToast).toHaveBeenCalledWith({
          title: `${MIRA.email} still has organizations through ${names}.`,
          description,
          variant: "success",
        }),
      );
    },
  );
});

describe("Turning organizations on without a plan", () => {
  async function openQuestion() {
    serve(() => []);
    await openNoPlan();
    fireEvent.click(
      await screen.findByRole("button", { name: "Turn on without a plan…" }),
    );
    return findDialog("Turn on without a plan?");
  }

  it("says who it is and what they get, and needs a reason", async () => {
    const { sent, handler } = answers({
      body: status([{ name: "Oakline", enabled: true }]),
    });
    const dialog = await openQuestion();
    accounts({
      email: MIRA.email,
      id: "mira",
      organizations: [
        { ...org("Oakline", "mira"), access_enabled: false },
        { ...org("Paid", "mira", true), access_enabled: false },
        org("Bare", "mira"),
        org("Theirs", "somebody-else"),
      ],
    });
    server.use(
      http.get(`${ACCESS}/users/mira`, () => HttpResponse.json(status())),
      http.put(`${ACCESS}/users/mira`, handler),
    );
    const turnOn = dialog.getByRole("button", {
      name: "Turn on without a plan",
    });
    type(dialog, "Account email", MIRA.email);
    press(dialog, "Check");
    expect(
      await dialog.findByText(
        "Account made Mar 4, 2025 · owns Oakline, Paid, Bare",
      ),
    ).toBeDefined();
    expect(dialog.getByText(`What ${MIRA.email} gets:`)).toBeDefined();
    expect(dialog.getByText("They can create an organization.")).toBeDefined();
    // What goes on with the account, before the press.
    for (const line of [
      "Oakline, which they own, turns on too. It has no plan, so it can't invite anyone or run workflows.",
      "Paid, which they own, turns on too.",
      "Bare, which they own, has no plan, so it can't invite anyone or run workflows.",
    ]) {
      expect(dialog.getByText(line)).toBeDefined();
    }
    expect(dialog.queryByText(/^Theirs/)).toBeNull();
    expect(turnOn).toHaveProperty("disabled", true);
    type(dialog, "Reason", " Demo ");
    await waitFor(() => expect(turnOn).toHaveProperty("disabled", false));
    fireEvent.click(turnOn);
    fireEvent.click(turnOn);

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith({
        title: `Organizations are on for ${MIRA.email}`,
        description: "The team organization they own is on too: Oakline.",
        variant: "success",
      }),
    );
    expect(sent).toEqual([{ note: "Demo" }]);
  });

  it("gives nothing to an address nobody signs in with, and leads to the usual job", async () => {
    const dialog = await openQuestion();
    accounts();
    type(dialog, "Account email", "nobody@agpt.test");
    press(dialog, "Check");
    expect(
      await dialog.findByText(
        "No account signs in with this address. Access can only be given to someone who has signed up.",
      ),
    ).toBeDefined();
    expect(
      dialog.getByRole("button", { name: "Turn on without a plan" }),
    ).toHaveProperty("disabled", true);
    press(dialog, "Set up a customer instead");

    const panel = await findDialog("Set up a customer");
    expect(panel.getByLabelText("Buyer's email")).toHaveProperty(
      "value",
      "nobody@agpt.test",
    );
  });

  it("says when they are on already, where a new reason would be lost", async () => {
    const dialog = await openQuestion();
    accounts({ email: MIRA.email, id: "mira" });
    server.use(
      http.get(`${ACCESS}/users/mira`, () =>
        HttpResponse.json(status([], { grant: MIRA, has_access: true })),
      ),
    );
    type(dialog, "Account email", MIRA.email);
    press(dialog, "Check");

    expect(
      await dialog.findByText(
        `Organizations are on for ${MIRA.email} already.`,
      ),
    ).toBeDefined();
    expect(dialog.queryByLabelText("Reason")).toBeNull();
  });

  it("turns nothing on before it is known whether they are on already", async () => {
    const dialog = await openQuestion();
    accounts({ email: MIRA.email, id: "mira" });
    let isDown = true;
    let answer = () => {};
    const isHeld = new Promise<void>((resolve) => {
      answer = resolve;
    });
    server.use(
      http.get(`${ACCESS}/users/mira`, async () => {
        await isHeld;
        return isDown
          ? HttpResponse.json({}, { status: 500 })
          : HttpResponse.json(status());
      }),
    );
    const turnOn = dialog.getByRole("button", {
      name: "Turn on without a plan",
    });
    try {
      type(dialog, "Account email", MIRA.email);
      press(dialog, "Check");
      await dialog.findByText(/^What/);
      type(dialog, "Reason", "Demo");
      expect(turnOn).toHaveProperty("disabled", true);
    } finally {
      answer();
    }

    await dialog.findByText(
      "Couldn't load whether organizations are on for them already.",
    );
    expect(turnOn).toHaveProperty("disabled", true);
    isDown = false;
    press(dialog, "Try again");
    await waitFor(() => expect(turnOn).toHaveProperty("disabled", false));
    expect(dialog.getByLabelText("Reason")).toHaveProperty("value", "Demo");
  });

  it("offers no second try after a lost answer until it is known what came of it", async () => {
    const dialog = await openQuestion();
    accounts({ email: MIRA.email, id: "mira" });
    let isDown = false;
    let isOn = false;
    let answer = () => {};
    const isHeld = new Promise<void>((resolve) => {
      answer = resolve;
    });
    server.use(
      http.get(`${ACCESS}/users/mira`, async () => {
        if (isDown) await isHeld;
        return isDown
          ? HttpResponse.json({}, { status: 500 })
          : HttpResponse.json(
              status([], isOn ? { grant: MIRA, has_access: true } : {}),
            );
      }),
      http.put(`${ACCESS}/users/mira`, () => {
        isDown = true;
        isOn = true;
        return HttpResponse.error();
      }),
    );
    type(dialog, "Account email", MIRA.email);
    press(dialog, "Check");
    await dialog.findByText(/^What/);
    type(dialog, "Reason", "Demo");
    const turnOn = dialog.getByRole("button", {
      name: "Turn on without a plan",
    });
    await waitFor(() => expect(turnOn).toHaveProperty("disabled", false));
    fireEvent.click(turnOn);

    const unknown = /it isn't known whether organizations are on/;
    try {
      // While the look after it is on its way.
      await dialog.findByText(unknown);
      expect(dialog.queryByText(/^Couldn't load whether/)).toBeNull();
      expect(turnOn).toHaveProperty("disabled", true);
    } finally {
      answer();
    }
    await dialog.findByText(/^Couldn't load whether/);
    expect(turnOn).toHaveProperty("disabled", true);
    expect(dialog.getByText(unknown)).toBeDefined();
    isDown = false;
    press(dialog, "Try again");
    expect(
      await dialog.findByText(
        `Organizations are on for ${MIRA.email} already.`,
      ),
    ).toBeDefined();
    expect(dialog.queryByText(unknown)).toBeNull();
  });

  it.each([
    [{ status: 403, body: { detail: "Not allowed" } }, "Not allowed"],
    [{ status: 0 }, /it isn't known whether organizations are on/],
  ])("doesn't say it is on when it isn't known to be", async (answer, why) => {
    const dialog = await openQuestion();
    accounts({ email: MIRA.email, id: "mira" });
    server.use(
      http.get(`${ACCESS}/users/mira`, () => HttpResponse.json(status())),
      http.put(`${ACCESS}/users/mira`, answers(answer).handler),
    );
    type(dialog, "Account email", MIRA.email);
    press(dialog, "Check");
    await dialog.findByText(/^What/);
    type(dialog, "Reason", "Demo");
    const turnOn = dialog.getByRole("button", {
      name: "Turn on without a plan",
    });
    await waitFor(() => expect(turnOn).toHaveProperty("disabled", false));
    fireEvent.click(turnOn);

    expect(await dialog.findByText(why)).toBeDefined();
    expect(mockToast).not.toHaveBeenCalled();
  });
});

describe("Coming from Admin > Users to set an account up", () => {
  function open(setUp: string, setups: (typeof SETUP)[] = []) {
    serve(() => [], setups);
    window.history.replaceState(
      null,
      "",
      `/admin/organizations?set-up=${setUp}`,
    );
    render(<TeamCustomers />);
  }

  it("opens the panel for the account with that id", async () => {
    accounts({ email: KAI.email, id: "kai" });
    open("kai");
    const panel = await findDialog("Set up a customer");

    expect(panel.getByLabelText("Buyer's email")).toHaveProperty(
      "value",
      KAI.email,
    );
    expect(window.location.search).toBe("");
  });

  it("doesn't take away the panel that staff opened while the account loaded", async () => {
    let answer = () => {};
    const isHeld = new Promise<void>((resolve) => {
      answer = resolve;
    });
    let isAnswered = false;
    server.use(
      http.get("*/api/auth/admin/get-user", async () => {
        await isHeld;
        isAnswered = true;
        return HttpResponse.json({ message: "Down" }, { status: 500 });
      }),
    );
    open("kai", [SETUP]);
    try {
      fireEvent.click(await screen.findByRole("button", { name: "Open Acme" }));
      await findDialog("Acme");
    } finally {
      answer();
    }

    await waitFor(() => expect(isAnswered).toBe(true));
    await waitFor(() => expect(mockToast).toHaveBeenCalled());
    expect(screen.getByRole("dialog", { name: "Acme" })).toBeDefined();
  });

  it("opens it empty for an address that no account has", async () => {
    open("new");
    const panel = await findDialog("Set up a customer");

    expect(panel.getByLabelText("Buyer's email")).toHaveProperty("value", "");
    expect(mockToast).not.toHaveBeenCalled();
  });
});
