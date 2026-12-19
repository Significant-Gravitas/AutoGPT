import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, test, vi } from "vitest";
import CollectionViewPage from "../[id]/page";
import {
  firstImage,
  hasPicture,
} from "../components/CollectionTable/components/FileCell/helpers";
import { runInputs } from "../components/RowButtons/helpers";

const toast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast, dismiss: vi.fn() }),
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ id: "expenses" }),
  usePathname: () => "/collections/expenses",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) => flag === "collections",
  useFlagStatus: (flag: string) => ({
    enabled: flag === "collections",
    ready: true,
    answered: true,
  }),
}));

vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token" }),
}));

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => TEST_BACKEND_BASE_URL,
    },
  };
});

const API = "/api/proxy/api/collections/expenses";
const LUNCH = {
  file_id: "f-lunch",
  name: "lunch.png",
  mime: "image/png",
  size: 2400,
  removed: false,
};
const OLD = {
  file_id: "f-old",
  name: "old.pdf",
  mime: "application/pdf",
  size: 1200,
  removed: true,
};
const TAXI = {
  file_id: "f-taxi",
  name: "taxi.pdf",
  mime: "application/pdf",
  size: 900,
  removed: false,
};
const FILES: Record<string, typeof LUNCH> = {
  "f-lunch": LUNCH,
  "f-old": OLD,
  "f-taxi": TAXI,
};
const ROW = {
  id: "r1",
  key: "Lunch",
  values: { item: "Lunch", receipt: [LUNCH, OLD] },
  pending: {},
  manual_fields: [],
  written_by: "otto",
  revision: 2,
  created_at: "2026-11-20T09:00:00Z",
  updated_at: "2026-11-21T09:00:00Z",
};

interface Write {
  values: { receipt?: { file_id: string }[] | null };
  based_on: number;
}

/** The row as the store keeps it: a write lands on the revision it names, or is
 *  refused as stale, and the next read shows what landed. */
function serve(start: object = ROW) {
  let row = start as typeof ROW;
  const saved: Write[] = [];
  const uploads: string[] = [];
  server.use(
    http.get(API, () =>
      HttpResponse.json({
        collection: {
          id: "expenses",
          name: "Expenses",
          fields: [
            { name: "item", type: "text" },
            { name: "receipt", type: "file" },
          ],
          key_field: "item",
          title_field: null,
          revision: 4,
          row_count: 1,
          updated_at: "2026-11-21T12:00:00Z",
        },
        limits: { collections: 50, rows: 5000, fields: 30, row_bytes: 8192 },
      }),
    ),
    http.get(`${API}/rows`, () => HttpResponse.json({ rows: [row], total: 1 })),
    http.get(`${API}/rules`, () => HttpResponse.json([])),
    http.patch(`${API}/rows/:rowID`, async ({ request }) => {
      const body = (await request.json()) as Write;
      saved.push(body);
      if (body.based_on !== row.revision) {
        return HttpResponse.json({ detail: "changed" }, { status: 409 });
      }
      const receipt = (body.values.receipt ?? []).map(
        (ref) => FILES[ref.file_id],
      );
      row = {
        ...row,
        revision: row.revision + 1,
        values: { ...row.values, receipt },
      };
      return HttpResponse.json(row);
    }),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/collections/expenses/files`,
      async ({ request }) => {
        const file = (await request.formData()).get("file") as File;
        uploads.push(file.name);
        return HttpResponse.json(TAXI);
      },
    ),
  );
  return { saved, uploads };
}

test("a file cell shows each file from the owner's files, and one since deleted", async () => {
  serve();
  render(<CollectionViewPage />);

  const table = within(await screen.findByRole("table"));
  const picture = await table.findByRole("img", { name: "lunch.png" });
  expect(picture.getAttribute("src")).toBe(
    "/api/proxy/api/workspace/files/f-lunch/preview?w=64",
  );
  expect(
    table.getByRole("link", { name: /lunch\.png/ }).getAttribute("href"),
  ).toBe("/api/proxy/api/workspace/files/f-lunch/download");
  expect(table.getByText("old.pdf · file removed")).toBeDefined();
  expect(table.queryByRole("link", { name: /old\.pdf/ })).toBeNull();
});

test("adding a file uploads it for the collection, and removing one keeps the rest", async () => {
  const { saved, uploads } = serve();
  render(<CollectionViewPage />);

  const picker = await screen.findByLabelText(
    "Choose a file for receipt of Lunch",
  );
  let refetched = () => {};
  const refetch = new Promise<void>((resolve) => (refetched = resolve));
  // Holds the row's refetch after the upload's save, then lets serve() answer it.
  server.use(
    http.get(`${API}/rows`, () => refetch.then(() => undefined), {
      once: true,
    }),
  );
  await userEvent.upload(
    picker,
    new File(["%PDF-1.4"], "taxi.pdf", { type: "application/pdf" }),
  );
  await waitFor(() => expect(saved).toHaveLength(1));
  try {
    // The cell still shows the files from before it: a remove now would drop taxi.pdf.
    expect(removeButton("lunch.png").disabled).toBe(true);
  } finally {
    refetched();
  }
  await screen.findByRole("link", { name: /taxi\.pdf/ });
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  // Holds the remove's save, then lets serve() answer it.
  server.use(
    http.patch(`${API}/rows/:rowID`, () => held.then(() => undefined), {
      once: true,
    }),
  );
  await userEvent.click(removeButton("lunch.png"));
  try {
    // Built from the files still shown, another removal or an add would put lunch.png back.
    expect(removeButton("old.pdf").disabled).toBe(true);
    expect((picker as HTMLInputElement).disabled).toBe(true);
  } finally {
    release();
  }

  await waitFor(() => expect(saved).toHaveLength(2));
  expect(uploads).toEqual(["taxi.pdf"]);
  expect(saved.map((write) => write.values)).toEqual([
    {
      receipt: [
        { file_id: "f-lunch" },
        { file_id: "f-old" },
        { file_id: "f-taxi" },
      ],
    },
    { receipt: [{ file_id: "f-old" }, { file_id: "f-taxi" }] },
  ]);
  await waitFor(() =>
    expect(screen.queryByRole("img", { name: "lunch.png" })).toBeNull(),
  );
  expect(screen.getByRole("link", { name: /taxi\.pdf/ })).toBeDefined();
  expect(screen.getByText("old.pdf · file removed")).toBeDefined();
});

function removeButton(name: string) {
  return screen.getByRole<HTMLButtonElement>("button", {
    name: `Remove ${name} from receipt of Lunch`,
  });
}

test("a file that lands after the row changed is saved against the row as it is now", async () => {
  const { saved } = serve();
  let release = () => {};
  const uploaded = new Promise<void>((resolve) => {
    release = resolve;
  });
  server.use(
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/collections/expenses/files`,
      async () => {
        await uploaded;
        return HttpResponse.json(TAXI);
      },
    ),
  );
  render(<CollectionViewPage />);

  try {
    await userEvent.upload(
      await screen.findByLabelText("Choose a file for receipt of Lunch"),
      new File(["%PDF-1.4"], "taxi.pdf", { type: "application/pdf" }),
    );
    // A second file picked now would save beside this one and drop it.
    const input = screen.getByLabelText<HTMLInputElement>(
      "Choose a file for receipt of Lunch",
    );
    expect(input.disabled).toBe(true);
    await userEvent.click(
      screen.getByRole("button", {
        name: "Remove lunch.png from receipt of Lunch",
      }),
    );
    await waitFor(() =>
      expect(screen.queryByRole("img", { name: "lunch.png" })).toBeNull(),
    );
  } finally {
    release();
  }

  await waitFor(() => expect(saved).toHaveLength(2));
  expect(saved[1]).toEqual({
    values: { receipt: [{ file_id: "f-old" }, { file_id: "f-taxi" }] },
    based_on: 3,
  });
});

test("only an image or PDF the preview route can draw gets a picture", () => {
  const logo = {
    ...LUNCH,
    file_id: "f-svg",
    name: "logo.svg",
    mime: "image/svg+xml",
  };
  const scan = {
    ...LUNCH,
    file_id: "f-big",
    name: "scan.png",
    size: 11_000_000,
  };
  const live = { ...OLD, removed: false };
  const renamed = { ...logo, file_id: "f-renamed", name: "logo.pdf" };
  const untyped = { ...live, mime: "application/octet-stream" };

  expect([logo, scan, live, LUNCH, renamed, untyped].map(hasPicture)).toEqual([
    false,
    false,
    true,
    true,
    false,
    false,
  ]);
  expect(firstImage([logo, scan, LUNCH])).toEqual(LUNCH);
});

test("a picture the preview route can't draw shows its file by name instead", async () => {
  serve();
  render(<CollectionViewPage />);

  const table = within(await screen.findByRole("table"));
  fireEvent.error(await table.findByRole("img", { name: "lunch.png" }));

  await waitFor(() =>
    expect(table.queryByRole("img", { name: "lunch.png" })).toBeNull(),
  );
  expect(table.getByRole("link", { name: /lunch\.png/ })).toBeDefined();
});

test("a file saved outside its collection's folder is attached, and says where it went", async () => {
  const { saved } = serve();
  const unfiled =
    "Saved at the top of your files, as its collection's folder couldn't be made: a folder holds the most it takes";
  server.use(
    http.post(`${TEST_BACKEND_BASE_URL}/api/collections/expenses/files`, () =>
      HttpResponse.json({ ...TAXI, unfiled }),
    ),
  );
  render(<CollectionViewPage />);

  await userEvent.upload(
    await screen.findByLabelText("Choose a file for receipt of Lunch"),
    new File(["%PDF-1.4"], "taxi.pdf", { type: "application/pdf" }),
  );

  await waitFor(() => expect(saved).toHaveLength(1));
  expect(toast).toHaveBeenCalledWith({
    title: "Added outside the collection's folder",
    description: unfiled,
  });
});

test("a row button passes a file field as its first file's reference", () => {
  const button = {
    label: "File it",
    library_agent_id: "lib-1",
    graph_id: "graph-1",
    graph_version: 1,
    inputs: { document: "receipt", what: "item" },
  };

  expect(runInputs(button, ROW as never)).toEqual({
    document: "workspace://f-lunch",
    what: "Lunch",
  });
});

test("a newer file Otto attached over mine reads as attached", async () => {
  const taxi = { ...LUNCH, file_id: "f-taxi", name: "taxi.pdf" };
  serve({
    ...ROW,
    pending: { receipt: [taxi] },
    pending_from: {
      receipt: {
        writer: "otto",
        writer_name: "Otto",
        at: "2026-11-21T10:00:00Z",
      },
    },
    manual_fields: ["receipt"],
    written_by: "user",
  });
  render(<CollectionViewPage />);

  await userEvent.click(
    await screen.findByRole("button", {
      name: "Otto wrote a newer receipt of Lunch",
    }),
  );
  const popover = await screen.findByRole("dialog");
  expect(popover.textContent).toContain(
    "Otto attached taxi.pdf after you attached lunch.png, old.pdf.",
  );
  expect(
    within(popover).getByRole("button", { name: "Use taxi.pdf" }),
  ).toBeDefined();
});
