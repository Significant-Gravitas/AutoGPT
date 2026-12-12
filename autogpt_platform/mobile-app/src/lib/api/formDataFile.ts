import { File } from "expo-file-system";

export interface FormDataFileInput {
  uri: string;
  name: string;
  type: string;
}

/**
 * Builds a FormData file part that Expo's fetch (`expo/fetch`) can serialize.
 *
 * Expo SDK 58 replaces `globalThis.fetch` with `expo/fetch`, which rejects
 * React Native's `{ uri, name, type }` objects and expects either a `Blob`
 * or an object with `bytes()`. Wrapping `expo-file-system`'s `File` keeps the
 * caller's `name` and `type` instead of the cache file's generated filename.
 */
export function formDataFile({ uri, name, type }: FormDataFileInput) {
  return {
    name,
    type,
    bytes: () => new File(uri).bytes(),
  } as unknown as Blob;
}
