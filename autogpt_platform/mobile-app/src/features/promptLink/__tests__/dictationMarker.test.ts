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

afterEach(() => mockFiles.clear());

test("a marker the action left moments ago lets dictation start, once", () => {
  mockFiles.set(MARKER, String(NOW - 2_000));

  expect(takeDictationMarker(NOW)).toBe(true);
  expect(mockFiles.has(MARKER)).toBe(false);
  expect(takeDictationMarker(NOW)).toBe(false);
});

test("no marker, an old one, or one that isn't a time never starts dictation", () => {
  expect(takeDictationMarker(NOW)).toBe(false);

  for (const value of [String(NOW - MARKER_MAX_AGE_MS - 1), String(NOW + 60_000), "soon", ""]) {
    mockFiles.set(MARKER, value);
    expect(takeDictationMarker(NOW)).toBe(false);
    expect(mockFiles.has(MARKER)).toBe(false);
  }
});
