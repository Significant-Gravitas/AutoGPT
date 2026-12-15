import { MARKER_MAX_AGE_MS, takeDictationMarker } from "../dictationMarker";

const mockFiles = new Map<string, string>();

jest.mock("expo-file-system", () => ({
  Paths: { document: "file:///documents" },
  File: function File(dir: string, name: string) {
    const uri = `${dir}/${name}`;
    return {
      get exists() {
        return mockFiles.has(uri);
      },
      textSync: () => mockFiles.get(uri) ?? "",
      delete: () => mockFiles.delete(uri),
    };
  },
}));

const MARKER = "file:///documents/shortcut-dictation.marker";
const NOW = 1_800_000_000_000;
const TOKEN = "shortcut-token";

afterEach(() => mockFiles.clear());

test("a marker the action left moments ago lets dictation start, once", () => {
  mockFiles.set(MARKER, `${TOKEN}\n${NOW - 2_000}`);

  expect(takeDictationMarker("different-token", NOW)).toBe(false);
  expect(mockFiles.has(MARKER)).toBe(true);
  expect(takeDictationMarker(TOKEN, NOW)).toBe(true);
  expect(mockFiles.has(MARKER)).toBe(false);
  expect(takeDictationMarker(TOKEN, NOW)).toBe(false);
});

test("no marker, an old one, or one that isn't a time never starts dictation", () => {
  expect(takeDictationMarker(TOKEN, NOW)).toBe(false);

  for (const value of [String(NOW - MARKER_MAX_AGE_MS - 1), String(NOW + 60_000), "soon", ""]) {
    mockFiles.set(MARKER, `${TOKEN}\n${value}`);
    expect(takeDictationMarker(TOKEN, NOW)).toBe(false);
    expect(mockFiles.has(MARKER)).toBe(false);
  }
});
