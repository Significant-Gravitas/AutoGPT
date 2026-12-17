// The app's tsconfig leaves out Node's types; jest runs this under Node.
declare const __dirname: string;
const fs = jest.requireActual<{ readFileSync(path: string, encoding: "utf8"): string }>("fs");
const path = jest.requireActual<{ join(...parts: string[]): string }>("path");

const ROOT = path.join(__dirname, "../../../..");

function source(file: string) {
  return fs.readFileSync(path.join(ROOT, file), "utf8");
}

// ActivityKit pairs the app's activity with the widget's by this type, so the
// two copies must stay the same.
test("the app and the widget share one TaskActivityAttributes", () => {
  expect(source("modules/task-activity/ios/TaskActivityAttributes.swift")).toBe(
    source("targets/widget/TaskActivityAttributes.swift"),
  );
});
