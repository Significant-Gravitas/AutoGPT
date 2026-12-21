import { ApiError } from "@/lib/autogpt-server-api/helpers";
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
  ["0,30 8 */2 * *", "0 8 */2 * *"],
  ["*/45  * * * *", "*/45 * * * *"],
  ["*/10,45 * * * *", "*/10 * * * *"],
  ["0 */03 * * *", "0 */3 * * *"],
  ["5/15 10 * * *", "5 10 * * *"],
  ["15 8 2-4 * *", "15 8 2 * *"],
  ["10 10 4 1-3 *", "10 10 1 1 *"],
  ["0 8 * * 2,mon-fri/2", "0 8 * * 2"],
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

test.each([403, 409])(
  "a %i refusal only retires the refused request",
  (status) => {
    const userId = "user-1";
    const args = (cron: string) => ({
      userId,
      create: { ...create, data: { ...create.data, cron } },
    });
    const monday = args("0 8 * * 1");
    const weekdays = args("0 8 * * 1-5");
    const request = () =>
      withLibraryScheduleCreateKey(weekdays, weekdays.create.data.cron);
    const original = withScheduleCreateKey(monday);
    const attempt = request();
    const error = new ApiError("Refused", status, {});
    forgetScheduleCreateKey({ userId, create: attempt, error });
    expect(withScheduleCreateKey(monday).data.schedule_id).toBe(
      original.data.schedule_id,
    );
    const next = request();
    expect(next.data.schedule_id).not.toBe(original.data.schedule_id);
    forgetScheduleCreateKey({ userId, create: original });
    expect(request().data.schedule_id).toBe(next.data.schedule_id);
  },
);

test("a conflict for the source preserves the committed Library retry", () => {
  const userId = "user-1";
  const original = withScheduleCreateKey({
    userId,
    create: { ...create, data: { ...create.data, cron: "0 8 * * 1" } },
  });
  const cron = "0 8 * * 1-5";
  const args = {
    userId,
    create: { ...create, data: { ...create.data, cron } },
  };
  const borrowed = withLibraryScheduleCreateKey(args, cron);
  forgetScheduleCreateKey({
    userId,
    create: borrowed,
    error: new Error("network"),
  });
  forgetScheduleCreateKey({
    userId,
    create: original,
    error: new ApiError("Conflict", 409, {}),
  });
  expect(withScheduleCreateKey(args).data.schedule_id).toBe(
    borrowed.data.schedule_id,
  );
  expect(withLibraryScheduleCreateKey(args, cron).data.schedule_id).toBe(
    borrowed.data.schedule_id,
  );
  forgetScheduleCreateKey({ userId, create: borrowed });
  expect(withScheduleCreateKey(args).data.schedule_id).not.toBe(
    borrowed.data.schedule_id,
  );
});

test("a first unanswered recommendation survives a rollback to the old picker", () => {
  const userId = "user-1";
  const cron = "0 8 * * 1-5";
  const args = {
    userId,
    create: { ...create, data: { ...create.data, cron } },
  };
  const legacy = {
    userId,
    create: { ...create, data: { ...create.data, cron: "0 8 * * 1" } },
  };
  const request = withLibraryScheduleCreateKey(args, cron);
  forgetScheduleCreateKey({
    userId,
    create: request,
    error: new Error("reply lost"),
  });
  expect(withScheduleCreateKey(legacy).data.schedule_id).toBe(
    request.data.schedule_id,
  );
  forgetScheduleCreateKey({ userId, create: request });
  expect(withScheduleCreateKey(legacy).data.schedule_id).not.toBe(
    request.data.schedule_id,
  );
});

test("a replacement cannot cause an earlier refused ID to be borrowed again", () => {
  const userId = "user-1";
  const cron = "0 8 * * 1-5";
  const args = {
    userId,
    create: { ...create, data: { ...create.data, cron } },
  };
  const legacy = {
    userId,
    create: { ...create, data: { ...create.data, cron: "0 8 * * 1" } },
  };
  const original = withScheduleCreateKey(legacy);
  const first = withLibraryScheduleCreateKey(args, cron);
  forgetScheduleCreateKey({
    userId,
    create: first,
    error: new ApiError("conflict", 409, {}),
  });
  const second = withLibraryScheduleCreateKey(args, cron);
  expect(second.data.schedule_id).not.toBe(original.data.schedule_id);
  forgetScheduleCreateKey({ userId, create: second });
  const third = withLibraryScheduleCreateKey(args, cron);
  expect(third.data.schedule_id).not.toBe(original.data.schedule_id);
  expect(third.data.schedule_id).not.toBe(second.data.schedule_id);
  expect(withScheduleCreateKey(legacy).data.schedule_id).toBe(
    original.data.schedule_id,
  );
});
