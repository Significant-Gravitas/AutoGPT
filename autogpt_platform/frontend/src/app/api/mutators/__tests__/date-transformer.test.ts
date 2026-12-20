import { describe, expect, it } from "vitest";

import { transformDates } from "../date-transformer";

describe("transformDates", () => {
  it("converts server timestamps with an explicit Z to Date", () => {
    const out = transformDates({ created_at: "2024-03-10T09:30:00Z" });
    expect(out.created_at).toBeInstanceOf(Date);
    expect((out.created_at as unknown as Date).toISOString()).toBe(
      "2024-03-10T09:30:00.000Z",
    );
  });

  it("leaves zone-less timestamps as strings", () => {
    const out = transformDates({ started_at: "2024-03-10T09:30:00" });
    expect(out.started_at).toBe("2024-03-10T09:30:00");
  });

  it("does not touch user graph inputs/outputs", () => {
    const payload = {
      id: "exec-1",
      created_at: "2024-03-10T09:30:00Z",
      inputs: { when: "2024-03-10T09:30:00", at: "2024-03-10T09:30:00Z" },
      outputs: { t: ["2024-03-10T09:30:00Z"] },
      input_data: { when: "2024-03-10T09:30:00Z" },
      output_data: { t: ["2024-03-10T09:30:00Z"] },
      credential_inputs: { c: { expires: "2024-03-10T09:30:00Z" } },
      nodes_input_masks: { n1: { when: "2024-03-10T09:30:00Z" } },
      input_default: { when: "2024-03-10T09:30:00Z" },
      payload: { when: "2024-03-10T09:30:00Z" },
      reviewed_data: { when: "2024-03-10T09:30:00Z" },
      agentInput: { when: "2024-03-10T09:30:00Z" },
    };
    const out = transformDates(payload);

    expect(out.created_at).toBeInstanceOf(Date);
    for (const key of [
      "inputs",
      "outputs",
      "input_data",
      "output_data",
      "credential_inputs",
      "nodes_input_masks",
      "input_default",
      "payload",
      "reviewed_data",
      "agentInput",
    ] as const) {
      expect(JSON.stringify(out[key])).toBe(JSON.stringify(payload[key]));
    }
  });

  it("keeps a collection row's cells as stored and converts its timestamps", () => {
    const row = {
      updated_at: "2026-12-10T09:00:00Z",
      values: { due: "2026-12-10T14:00:00Z", note: "2026-12-11T08:00:00Z" },
      pending: { due: "2026-12-12T14:00:00Z" },
      pending_from: { due: { writer: "otto", at: "2026-12-10T10:00:00Z" } },
    };
    const out = transformDates(row);

    expect(out.values).toEqual(row.values);
    expect(out.pending).toEqual(row.pending);
    expect(out.updated_at).toBeInstanceOf(Date);
    expect(out.pending_from.due.at).toBeInstanceOf(Date);
  });

  it("keeps what a row shows of other rows as the strings the server sent", () => {
    const stamp = "2026-12-01T10:00:00Z";
    const row = {
      created_at: stamp,
      links: { company: [{ id: "r2", title: stamp }] },
      hops: { "company.since": stamp },
      pending_from: { company: { writer: "otto", at: stamp, titles: [stamp] } },
    };
    const out = transformDates(row);
    const searched = transformDates([{ id: "r2", title: stamp }]);

    expect(out.links.company[0].title).toBe(stamp);
    expect(out.hops["company.since"]).toBe(stamp);
    expect(out.pending_from.company.titles).toEqual([stamp]);
    expect(searched[0].title).toBe(stamp);
    expect(out.created_at).toBeInstanceOf(Date);
    expect(out.pending_from.company.at).toBeInstanceOf(Date);
  });

  it("skips user payloads nested inside lists of executions", () => {
    const out = transformDates([
      {
        started_at: "2024-03-10T09:30:00Z",
        inputs: { d: "2024-03-10T09:30:00Z" },
      },
    ]);
    expect(out[0].started_at).toBeInstanceOf(Date);
    expect(out[0].inputs.d).toBe("2024-03-10T09:30:00Z");
  });
});
