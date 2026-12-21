import { afterEach, describe, expect, test } from "vitest";
import {
  forgetScheduleCreateKey,
  withScheduleCreateKey,
  withLibraryScheduleCreateKey,
} from "./schedule-create-key";

const create = {
  graphId: "graph-1",
  data: { name: "Morning run", cron: "0 9 * * *", inputs: { topic: "news" } },
};

afterEach(() => {
  window.sessionStorage.clear();
});

describe("schedule create keys", () => {
  test("a late answer to an earlier attempt leaves the key a newer attempt took", () => {
    const userId = "user-1";
    const earlier = withScheduleCreateKey({ userId, create });
    forgetScheduleCreateKey({ userId, create: earlier });
    const newer = withScheduleCreateKey({ userId, create });

    forgetScheduleCreateKey({ userId, create: earlier });

    expect(withScheduleCreateKey({ userId, create }).data.schedule_id).toBe(
      newer.data.schedule_id,
    );
    expect(newer.data.schedule_id).not.toBe(earlier.data.schedule_id);
  });

  test("another account signed in to the same tab doesn't inherit a key", () => {
    const first = withScheduleCreateKey({ userId: "user-1", create });

    const other = withScheduleCreateKey({ userId: "user-2", create });

    expect(other.data.schedule_id).not.toBe(first.data.schedule_id);
    expect(
      withScheduleCreateKey({ userId: "user-1", create }).data.schedule_id,
    ).toBe(first.data.schedule_id);
  });
});

test.each([
  ["0 8 * * 1-5", "0 8 * * 1"],
  ["0,45 * * * *", "0 * * * *"],
])(
  "an unanswered Library request keeps its ID after upgrading %s",
  (cron, previous) => {
    const userId = "user-1";
    const original = withScheduleCreateKey({
      userId,
      create: { ...create, data: { ...create.data, cron: previous } },
    });
    const args = {
      userId,
      create: { ...create, data: { ...create.data, cron } },
    };
    const attempt = withLibraryScheduleCreateKey(args, cron);
    expect(attempt.data.schedule_id).toBe(original.data.schedule_id);
    expect(attempt.data.cron).toBe(cron);
    expect(
      withScheduleCreateKey({ userId, create: original }).data.schedule_id,
    ).toBe(original.data.schedule_id);
    expect(withLibraryScheduleCreateKey(args, cron).data.schedule_id).toBe(
      original.data.schedule_id,
    );
    forgetScheduleCreateKey({ userId, create: attempt });
    expect(withLibraryScheduleCreateKey(args, cron).data.schedule_id).not.toBe(
      original.data.schedule_id,
    );
  },
);

test("answering the original request releases every borrowed Library key", () => {
  const userId = "user-1";
  const original = withScheduleCreateKey({
    userId,
    create: { ...create, data: { ...create.data, cron: "0 8 * * 1" } },
  });
  const upgraded = (cron: string) => ({
    userId,
    create: { ...create, data: { ...create.data, cron } },
  });
  const ranges = ["0 8 * * 1-5", "0 8 * * 1-3"];
  for (const cron of ranges) {
    const attempt = withLibraryScheduleCreateKey(upgraded(cron), cron);
    forgetScheduleCreateKey({
      userId,
      create: attempt,
      error: new Error("offline"),
    });
    expect(attempt.data.schedule_id).toBe(original.data.schedule_id);
  }
  forgetScheduleCreateKey({ userId, create: original });
  const builder = withScheduleCreateKey(upgraded(ranges[0]));
  const library = withLibraryScheduleCreateKey(upgraded(ranges[1]), ranges[1]);
  expect(builder.data.schedule_id).not.toBe(original.data.schedule_id);
  expect(library.data.schedule_id).not.toBe(original.data.schedule_id);
  expect(library.data.schedule_id).not.toBe(builder.data.schedule_id);
});
