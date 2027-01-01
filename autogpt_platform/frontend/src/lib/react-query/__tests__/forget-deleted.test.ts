import { QueryClient, QueryObserver } from "@tanstack/react-query";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { forgetDeleted, LEAVING_MS } from "../forget-deleted";

const PATH = "/api/things/one";
const read = vi.fn(async () => "read");

beforeEach(() => {
  vi.useFakeTimers();
  read.mockClear();
});
afterEach(() => vi.useRealTimers());

async function show(queryClient: QueryClient, address: string) {
  const observer = new QueryObserver(queryClient, {
    queryKey: [address],
    queryFn: read,
  });
  const leave = observer.subscribe(() => {});
  await vi.advanceTimersByTimeAsync(0);
  return leave;
}

function kept(queryClient: QueryClient) {
  return queryClient
    .getQueryCache()
    .getAll()
    .map(({ queryKey }) => queryKey[0]);
}

it("takes out what nobody shows at once, and the rest as it is left", async () => {
  const queryClient = new QueryClient();
  queryClient.setQueryData([`${PATH}/runs`], "read");
  queryClient.setQueryData(["/api/things/one-more"], "read");
  const leavePage = await show(queryClient, PATH);
  const leaveDialog = await show(queryClient, `${PATH}/preview`);

  forgetDeleted(queryClient, PATH);
  expect(kept(queryClient)).toEqual([
    "/api/things/one-more",
    PATH,
    `${PATH}/preview`,
  ]);

  leaveDialog();
  await vi.advanceTimersByTimeAsync(0);
  expect(kept(queryClient)).toEqual(["/api/things/one-more", PATH]);
  expect(queryClient.getQueryCache().hasListeners()).toBe(true);

  leavePage();
  await vi.advanceTimersByTimeAsync(0);
  expect(kept(queryClient)).toEqual(["/api/things/one-more"]);
  expect(queryClient.getQueryCache().hasListeners()).toBe(false);
  expect(read).toHaveBeenCalledTimes(2);
});

it("stops listening after a while where something goes on showing it", async () => {
  const queryClient = new QueryClient();
  const closePanel = await show(queryClient, PATH);

  forgetDeleted(queryClient, PATH);
  await vi.advanceTimersByTimeAsync(LEAVING_MS - 1);
  expect(queryClient.getQueryCache().hasListeners()).toBe(true);

  await vi.advanceTimersByTimeAsync(1);
  expect(queryClient.getQueryCache().hasListeners()).toBe(false);
  expect(kept(queryClient)).toEqual([PATH]);
  expect(read).toHaveBeenCalledTimes(1);
  closePanel();
});
