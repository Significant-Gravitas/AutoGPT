import type { Locator, Page } from "@playwright/test";
import { BuildPage, createUniqueAgentName } from "../pages/build.page";
import { expect, test } from "./fixtures";

test.describe("builder save journey", () => {
  test.use({
    expectedResponses: [
      { status: 400, url: "/api/proxy/api/graphs", method: "POST" },
    ],
  });

  test("saving with a required field left empty names the field, saves nothing, and saves once it is filled", async ({
    page,
    journeyUser: _user,
  }) => {
    const buildPage = new BuildPage(page);
    const agentName = createUniqueAgentName("Journey unnamed output");
    await buildPage.open();
    await buildPage.addBlockByClick("Agent Output");
    await buildPage.waitForNodeOnCanvas(1);
    const outputNode = buildPage.getNodeLocatorByTitle("Agent Output");

    await buildPage.saveAgent(agentName, "Builder save journey");

    await expect(page.getByText("Couldn't save your workflow")).toBeVisible();
    await expect(
      page.getByText(/Agent Output › Name: This field is required/),
    ).toBeVisible();
    await expect(page.getByText(/has no attribute/)).toHaveCount(0);
    await expect(
      outputNode.getByText("This field is required"),
      "the empty field should be marked on its node",
    ).toBeVisible();
    await expect(page).not.toHaveURL(/flowID=/);
    expect(await libraryAgentNames(page, agentName)).toEqual([]);

    await page.keyboard.press("Escape");
    await outputNode
      .getByRole("textbox", { name: "Name", exact: true })
      .fill("greeting");
    await buildPage.saveAgent(agentName, "Builder save journey");
    await buildPage.waitForSaveComplete();

    await expect(outputNode.getByText("This field is required")).toHaveCount(0);
    expect(await libraryAgentNames(page, agentName)).toEqual([agentName]);
  });
});

test.describe("builder save journey: an integer beyond 2^53", () => {
  const NUMBER_INPUT_BLOCK_ID = "96dae2bb-97a2-41c2-bd2f-13a3b5a8ea98";
  const STORED = "9007199254740993";

  test("a workflow's stored integer beyond 2^53 keeps every digit when the workflow is only renamed and saved in the builder", async ({
    page,
    journeyUser: _user,
  }) => {
    const name = createUniqueAgentName("Journey big integer");
    // Sent as text: a JavaScript object would round the integer before it
    // left the test.
    const created = await page.request.post("/api/proxy/api/graphs", {
      headers: { "Content-Type": "application/json" },
      data: JSON.stringify({
        source: "upload",
        graph: {
          name,
          description: "A stored integer beyond 2^53",
          is_active: true,
          nodes: [
            {
              id: "order-id",
              block_id: NUMBER_INPUT_BLOCK_ID,
              input_default: { name: "order_id", value: "@stored" },
              metadata: { position: { x: 0, y: 0 } },
            },
          ],
          links: [],
        },
      }).replace('"@stored"', STORED),
    });
    expect(created.ok(), `creating the workflow: ${created.status()}`).toBe(
      true,
    );
    const { id: graphID } = (await created.json()) as { id: string };
    expect(
      await storedValue(page, graphID, 1),
      "the workflow should store the integer as sent",
    ).toBe(STORED);

    const buildPage = new BuildPage(page);
    await page.goto(`/build?flowID=${graphID}&flowVersion=1`);
    await buildPage.closeTutorial();
    await expect(
      buildPage
        .getNodeLocatorByTitle("Agent Number Input")
        .getByRole("spinbutton"),
      "the builder should show the stored integer",
    ).toHaveValue(STORED);

    const saved = page.waitForResponse(
      (response) =>
        response.request().method() === "PUT" &&
        new URL(response.url()).pathname === `/api/proxy/api/graphs/${graphID}`,
    );
    await buildPage.saveAgent(`${name} renamed`);
    const response = await saved;
    expect(response.ok(), `saving the workflow: ${response.status()}`).toBe(
      true,
    );
    const { graph } = (await response.json()) as {
      graph: { id: string; version: number };
    };
    expect(graph, "the save should make a new version").toMatchObject({
      id: graphID,
      version: 2,
    });

    expect(
      [STORED, `"${STORED}"`],
      "the saved version should hold every digit",
    ).toContain(await storedValue(page, graphID, graph.version));
  });
});

test.describe("builder save journey: an Any input's stored list", () => {
  const AGENT_OUTPUT_BLOCK_ID = "363ae599-353e-4804-937e-b2ee3cef3da4";
  const STORED = [1, -2, { x: 3, y: [4] }];
  const EDITED = [1, 5, { x: 4, y: [4] }];

  test("an Agent Output's stored list of numbers and an object shows each item, and edited items keep their types through a save and a reload", async ({
    page,
    journeyUser: _user,
  }) => {
    const name = createUniqueAgentName("Journey stored list");
    const created = await page.request.post("/api/proxy/api/graphs", {
      data: {
        source: "upload",
        graph: {
          name,
          description: "A stored list of numbers and an object",
          is_active: true,
          nodes: [
            {
              id: "result",
              block_id: AGENT_OUTPUT_BLOCK_ID,
              input_default: { name: "result", value: STORED },
              metadata: { position: { x: 0, y: 0 } },
            },
          ],
          links: [],
        },
      },
    });
    expect(created.ok(), `creating the workflow: ${created.status()}`).toBe(
      true,
    );
    const { id: graphID } = (await created.json()) as { id: string };

    const buildPage = new BuildPage(page);
    await page.goto(`/build?flowID=${graphID}&flowVersion=1`);
    await buildPage.closeTutorial();
    const output = buildPage.getNodeLocatorByTitle("Agent Output");
    await expectStoredList(output, ["1", "-2"], { x: 3, y: [4] });

    await output.getByRole("spinbutton").nth(1).fill("5");
    await output.locator("textarea").fill('{"x": 4, "y": [4]}');
    const saved = page.waitForResponse(
      (response) =>
        response.request().method() === "PUT" &&
        new URL(response.url()).pathname === `/api/proxy/api/graphs/${graphID}`,
    );
    await buildPage.saveAgent(`${name} edited`);
    const response = await saved;
    expect(response.ok(), `saving the workflow: ${response.status()}`).toBe(
      true,
    );
    const { graph } = (await response.json()) as {
      graph: { version: number };
    };
    expect(
      await storedOutputValue(page, graphID, graph.version),
      "the saved version should keep numbers as numbers and the object as an object",
    ).toEqual(EDITED);

    await page.goto(`/build?flowID=${graphID}&flowVersion=${graph.version}`);
    await buildPage.closeTutorial();
    await expectStoredList(
      buildPage.getNodeLocatorByTitle("Agent Output"),
      ["1", "5"],
      { x: 4, y: [4] },
    );
  });
});

// The Agent Output's Value shows a stored list as a list: a number field per
// number and a JSON box per object, never the list joined into text.
async function expectStoredList(
  output: Locator,
  numbers: string[],
  object: unknown,
) {
  await expect(
    output.getByRole("combobox", { name: "Value — variant" }),
    "the Value field should show the stored list as a list",
  ).toHaveText("array");
  const numberFields = output.getByRole("spinbutton");
  await expect(numberFields).toHaveCount(numbers.length);
  for (const [index, value] of numbers.entries()) {
    await expect(numberFields.nth(index)).toHaveValue(value);
  }
  const json = output.locator("textarea");
  await expect(json).toHaveCount(1);
  expect(JSON.parse(await json.inputValue())).toEqual(object);
}

async function storedOutputValue(page: Page, graphID: string, version: number) {
  const response = await page.request.get(
    `/api/proxy/api/graphs/${graphID}/versions/${version}`,
  );
  expect(response.ok(), `reading the workflow: ${response.status()}`).toBe(
    true,
  );
  const { nodes } = (await response.json()) as {
    nodes: { input_default: { value?: unknown } }[];
  };
  expect(nodes, "the workflow should have one step").toHaveLength(1);
  return nodes[0].input_default.value;
}

// The Number Input's value in a version of the workflow, as the backend
// wrote it: a number bare, a string in quotes. Read from the text, since
// JSON.parse would round a number past 2^53. Only a whole integer or a whole
// quoted digit string counts, so an exponent or a suffix can't pass as the
// digits it starts with.
async function storedValue(page: Page, graphID: string, version: number) {
  const response = await page.request.get(
    `/api/proxy/api/graphs/${graphID}/versions/${version}`,
  );
  expect(response.ok(), `reading the workflow: ${response.status()}`).toBe(
    true,
  );
  const values = [
    ...(await response.text()).matchAll(/"value":\s*(-?\d+|"-?\d+")\s*[,}\]]/g),
  ].map((match) => match[1]);
  expect(values, "the workflow should store one value").toHaveLength(1);
  return values[0];
}

async function libraryAgentNames(page: Page, name: string) {
  const response = await page.request.get("/api/proxy/api/library/agents", {
    params: { search_term: name },
  });
  expect(response.ok(), `GET library agents: ${response.status()}`).toBe(true);
  const body = (await response.json()) as { agents: { name: string }[] };
  return body.agents.map((agent) => agent.name);
}
