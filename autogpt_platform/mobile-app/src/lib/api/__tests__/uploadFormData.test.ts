import { File } from "expo-file-system";

import { transcribe, TranscribeError } from "@/lib/api/transcribe";
import { uploadSessionFile } from "@/lib/api/workspace";

// Match the native Expo SDK 58 runtime: RN's FormData patched by Expo,
// serialized by expo/fetch's `convertFormDataAsync`.
const rnFormDataModule = jest.requireActual(
  "react-native/Libraries/Network/FormData",
) as { default?: typeof FormData };
const RNFormData =
  rnFormDataModule.default ?? (rnFormDataModule as unknown as typeof FormData);
const { installFormDataPatch } = jest.requireActual(
  "expo/build/winter/FormData",
) as {
  installFormDataPatch: (formData: typeof FormData) => typeof FormData;
};
const { convertFormDataAsync } = jest.requireActual(
  "expo/build/winter/fetch/convertFormData",
) as {
  convertFormDataAsync: (
    formData: FormData,
    boundary?: string,
  ) => Promise<{ body: Uint8Array; boundary: string }>;
};

jest.mock("expo-file-system", () => ({
  File: jest.fn(),
}));
jest.mock("@/lib/auth/token", () => ({
  assertSameSession: jest.fn(),
  clearAccessToken: jest.fn(),
  getAccessToken: jest.fn(async () => "test-token"),
  sessionMark: jest.fn(() => "session-1"),
}));
jest.mock("@/lib/auth/nativeSession", () => ({
  getSessionCookie: jest.fn(() => "session=abc"),
}));

const ExpoFormData = installFormDataPatch(RNFormData);
const MockFile = jest.mocked(File);
const originalFetch = globalThis.fetch;
const originalFormData = globalThis.FormData;

beforeEach(() => {
  globalThis.FormData = ExpoFormData;
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  globalThis.FormData = originalFormData;
  jest.clearAllMocks();
});

function mockFileBytes(bytes: Uint8Array) {
  MockFile.mockImplementation(
    () => ({ bytes: jest.fn(async () => bytes) }) as unknown as File,
  );
}

function decodeLatin1(bytes: Uint8Array) {
  return Array.from(bytes, (byte) => String.fromCharCode(byte)).join("");
}

describe("uploadSessionFile", () => {
  it("builds a FormData body that expo/fetch serializes with the original name, type and bytes", async () => {
    const fileBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0]);
    mockFileBytes(fileBytes);

    let capturedBody: FormData | undefined;
    globalThis.fetch = jest.fn(async (_url: unknown, init?: RequestInit) => {
      capturedBody = init?.body as FormData;
      return {
        ok: true,
        status: 200,
        json: async () => ({
          file_id: "file-1",
          name: "IMG_0001.jpg",
          path: "/sessions/sess-1/IMG_0001.jpg",
          mime_type: "image/jpeg",
          size_bytes: fileBytes.length,
        }),
      } as Response;
    }) as unknown as typeof fetch;

    const uploaded = await uploadSessionFile("sess-1", {
      uri: "file:///cache/ImageManipulator/random-uuid.jpg",
      name: "IMG_0001.jpg",
      mimeType: "image/jpeg",
    });

    expect(uploaded.file_id).toBe("file-1");
    expect(capturedBody).toBeInstanceOf(ExpoFormData);

    const { body } = await convertFormDataAsync(capturedBody!, "TESTBOUNDARY");
    const serialized = decodeLatin1(body);

    expect(MockFile).toHaveBeenCalledWith(
      "file:///cache/ImageManipulator/random-uuid.jpg",
    );
    expect(serialized).toContain(
      'content-disposition: form-data; name="file"; filename="IMG_0001.jpg"',
    );
    expect(serialized).toContain("content-type: image/jpeg");
    expect(serialized).toContain(decodeLatin1(fileBytes));
  });

  it("rebuilds a serializable FormData body when retrying after 401", async () => {
    const fileBytes = new Uint8Array([1, 2, 3, 4]);
    mockFileBytes(fileBytes);

    const bodies: FormData[] = [];
    globalThis.fetch = jest.fn(async (_url: unknown, init?: RequestInit) => {
      const formData = init?.body as FormData;
      bodies.push(formData);
      await convertFormDataAsync(formData, "TESTBOUNDARY");
      if (bodies.length === 1) {
        return { ok: false, status: 401 } as Response;
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          file_id: "file-2",
          name: "photo.jpg",
          path: "/sessions/sess-1/photo.jpg",
          mime_type: "image/jpeg",
          size_bytes: fileBytes.length,
        }),
      } as Response;
    }) as unknown as typeof fetch;

    const uploaded = await uploadSessionFile("sess-1", {
      uri: "file:///cache/photo.jpg",
      name: "photo.jpg",
      mimeType: "image/jpeg",
    });

    expect(uploaded.file_id).toBe("file-2");
    expect(bodies).toHaveLength(2);
    expect(bodies[0]).not.toBe(bodies[1]);
  });
});

describe("transcribe", () => {
  it("builds a FormData body that expo/fetch serializes with recording.m4a and context", async () => {
    const audioBytes = new Uint8Array([0x00, 0x00, 0x00, 0x20]);
    mockFileBytes(audioBytes);

    let capturedBody: FormData | undefined;
    globalThis.fetch = jest.fn(async (_url: unknown, init?: RequestInit) => {
      capturedBody = init?.body as FormData;
      return {
        ok: true,
        status: 200,
        json: async () => ({ text: "hello world" }),
      } as Response;
    }) as unknown as typeof fetch;

    const text = await transcribe("file:///cache/audio-123.m4a", "draft text");

    expect(text).toBe("hello world");
    expect(capturedBody).toBeInstanceOf(ExpoFormData);

    const { body } = await convertFormDataAsync(capturedBody!, "TESTBOUNDARY");
    const serialized = decodeLatin1(body);

    expect(MockFile).toHaveBeenCalledWith("file:///cache/audio-123.m4a");
    expect(serialized).toContain(
      'content-disposition: form-data; name="audio"; filename="recording.m4a"',
    );
    expect(serialized).toContain("content-type: audio/m4a");
    expect(serialized).toContain('content-disposition: form-data; name="context"');
    expect(serialized).toContain("draft text");
  });

  it("wraps a file-read failure during fetch as TranscribeError(null)", async () => {
    MockFile.mockImplementation(
      () =>
        ({
          bytes: jest.fn(async () => {
            throw new Error("missing file");
          }),
        }) as unknown as File,
    );

    globalThis.fetch = jest.fn(async (_url: unknown, init?: RequestInit) => {
      await convertFormDataAsync(init?.body as FormData, "TESTBOUNDARY");
      return { ok: true, status: 200, json: async () => ({ text: "" }) } as Response;
    }) as unknown as typeof fetch;

    await expect(transcribe("file:///cache/missing.m4a")).rejects.toMatchObject({
      name: TranscribeError.name,
      status: null,
    });
  });
});
