import { setFlagsFromString } from "node:v8";
import { runInNewContext } from "node:vm";
import { expect, it } from "vitest";

function nextTask() {
  return new Promise((done) => setTimeout(done, 0));
}

// Tests that watch for something flashing on screen rely on this: an observer
// that has gone silent sees nothing, so they fail or, worse, pass. happy-dom
// before 20.11.2 needs our patch for it (patches/happy-dom@20.8.9.patch).
it("a MutationObserver still reports after a garbage collection", async () => {
  setFlagsFromString("--expose-gc");
  const collectGarbage: () => void = runInNewContext("gc");
  const added: string[] = [];
  const observer = new MutationObserver((records) =>
    records.forEach((record) =>
      record.addedNodes.forEach((node) => added.push(node.nodeName)),
    ),
  );
  observer.observe(document.body, { childList: true });
  await nextTask();

  collectGarbage();
  document.body.append(document.createElement("i"));
  await nextTask();

  expect(added).toEqual(["I"]);
  observer.disconnect();
});
