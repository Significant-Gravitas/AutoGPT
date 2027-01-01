import { act, renderHook } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

import { JUST_YOU, type ConnectOwner } from "../owner/ConnectOwner";
import { useConnectServiceDialog } from "../useConnectServiceDialog";

const { giveNew, sayStillYours } = vi.hoisted(() => ({
  giveNew: vi.fn(),
  sayStillYours: vi.fn(),
}));

vi.mock("../owner/useGiveNewConnection", () => ({
  useGiveNewConnection: () => ({
    giveNewConnection: giveNew,
    ownListRead: () => Promise.resolve(),
  }),
  sayStillYours,
}));

vi.mock("@/app/api/__generated__/endpoints/integrations/integrations", () => ({
  useGetV1ListProviders: () => ({ data: [] }),
}));

const DESIGN: ConnectOwner = {
  kind: "team",
  id: "team-design",
  name: "Design",
  memberCount: 9,
};
const OPS: ConnectOwner = { ...DESIGN, id: "team-ops", name: "Ops" };
const MADE = { id: "made-here" } as CredentialsMetaResponse;

const open = () =>
  renderHook(() =>
    useConnectServiceDialog({
      open: true,
      onOpenChange: vi.fn(),
      askWhose: { orgID: "org-acme", preset: DESIGN },
    }),
  ).result;

afterEach(() => vi.clearAllMocks());

it("gives it to whoever was chosen when connecting began", () => {
  const dialog = open();
  const { handleSuccess } = dialog.current;
  act(() => handleSuccess(MADE));
  expect(giveNew).toHaveBeenCalledWith(
    expect.objectContaining({ credential: MADE, owner: DESIGN }),
  );
});

it.each([
  ["nobody else", JUST_YOU],
  ["another team", OPS],
])(
  "gives it to nobody when the choice on screen has become %s",
  (_, chosen) => {
    const dialog = open();
    const { handleSuccess } = dialog.current;
    act(() => dialog.current.setOwner(chosen));
    act(() => handleSuccess(MADE));
    expect(giveNew).not.toHaveBeenCalled();
    expect(sayStillYours).toHaveBeenCalledOnce();
  },
);

it("leaves a dialog alone that was opened again, but tells the page of the connection", () => {
  const onOpenChange = vi.fn();
  const onConnected = vi.fn();
  const { result, rerender } = renderHook(
    ({ isOpen }) =>
      useConnectServiceDialog({
        open: isOpen,
        onOpenChange,
        onConnected,
        askWhose: { orgID: "org-acme", preset: null },
      }),
    { initialProps: { isOpen: true } },
  );
  const { handleSuccess } = result.current;
  rerender({ isOpen: false });
  rerender({ isOpen: true });
  act(() => handleSuccess(MADE));
  expect(onConnected).toHaveBeenCalledWith(MADE);
  expect(onOpenChange).not.toHaveBeenCalled();
  act(() => result.current.handleSuccess(MADE));
  expect(onOpenChange).toHaveBeenCalledWith(false);
});

it("gives it to nobody when another organization is open by then", () => {
  const { result, rerender } = renderHook(
    ({ orgID }) =>
      useConnectServiceDialog({
        open: true,
        onOpenChange: vi.fn(),
        askWhose: { orgID, preset: DESIGN },
      }),
    { initialProps: { orgID: "org-acme" } },
  );
  const { handleSuccess } = result.current;
  rerender({ orgID: "org-elsewhere" });
  act(() => handleSuccess(MADE));
  expect(giveNew).not.toHaveBeenCalled();
  expect(sayStillYours).toHaveBeenCalledOnce();
});
