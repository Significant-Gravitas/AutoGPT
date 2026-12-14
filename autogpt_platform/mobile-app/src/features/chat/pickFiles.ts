import * as DocumentPicker from "expo-document-picker";
import { File } from "expo-file-system";
import { ImageManipulator, SaveFormat, type ImageRef } from "expo-image-manipulator";
import * as ImagePicker from "expo-image-picker";

import { chooseAction } from "@/lib/actionMenu";

import {
  imageTypeFromName,
  MAX_PHOTO_SIDE,
  nameFromUri,
  PHOTO_QUALITY,
  shrinkFormat,
  withExtension,
  type PickedFile,
} from "./attachmentHelpers";

export type AttachSource = "camera" | "photos" | "files";

/** The person said no to the camera, now or for good. */
export class CameraBlockedError extends Error {}

/** The native choice between the camera, the photo library and files; null when cancelled. */
export function chooseAttachSource() {
  return chooseAction<AttachSource>(
    "Attach",
    [
      { id: "camera", label: "Take photo" },
      { id: "photos", label: "Photo library" },
      { id: "files", label: "Files" },
    ],
    { hideTitleOnIOS: true },
  );
}

/** The picks as they are; a photo comes marked to shrink before it uploads. */
export async function pickFrom(source: AttachSource, limit: number) {
  if (source === "files") return pickDocuments();
  return source === "camera" ? takePhoto() : pickPhotos(limit);
}

async function takePhoto(): Promise<PickedFile[]> {
  const permission = await ImagePicker.requestCameraPermissionsAsync();
  if (!permission.granted) throw new CameraBlockedError();
  const result = await ImagePicker.launchCameraAsync({
    mediaTypes: ["images"],
    quality: 1,
  });
  if (result.canceled) return [];
  return result.assets.map(toPickedPhoto);
}

// The system photo picker needs no library permission to choose photos.
async function pickPhotos(limit: number): Promise<PickedFile[]> {
  const result = await ImagePicker.launchImageLibraryAsync({
    mediaTypes: ["images"],
    allowsMultipleSelection: true,
    selectionLimit: limit,
    quality: 1,
  });
  if (result.canceled) return [];
  return result.assets.map(toPickedPhoto);
}

function toPickedPhoto(asset: ImagePicker.ImagePickerAsset): PickedFile {
  const name = asset.fileName || nameFromUri(asset.uri, "photo");
  // Without a type a photo isn't shrunk, so a GIF or PNG never turns into a JPEG.
  const mimeType = asset.mimeType ?? imageTypeFromName(name) ?? "application/octet-stream";
  return {
    name,
    uri: asset.uri,
    mimeType,
    size: asset.fileSize,
    isImage: true,
    shrinkFirst: true,
  };
}

/**
 * A phone camera's photo runs to several megabytes, sometimes as HEIC: over
 * the size the model takes an image at, in a format it can't read, and slow
 * to send on a mobile network. Decoding it straight to a smaller size keeps
 * the full-size bitmap out of memory, and saving it again drops its EXIF
 * data, location included. A photo this phone can't decode goes as it is;
 * one that decodes but won't save throws, so its original never goes out.
 */
export async function shrinkPhoto(photo: PickedFile): Promise<PickedFile> {
  const original = { ...photo, shrinkFirst: false };
  const format = shrinkFormat(photo.mimeType);
  if (!format) return original;
  let image: ImageRef;
  try {
    image = await ImageManipulator.manipulate(photo.uri, {
      maxWidth: MAX_PHOTO_SIDE,
      maxHeight: MAX_PHOTO_SIDE,
    }).renderAsync();
  } catch {
    return original;
  }
  const saved = await image.saveAsync({
    format: format === "png" ? SaveFormat.PNG : SaveFormat.JPEG,
    compress: PHOTO_QUALITY,
  });
  return {
    name: withExtension(photo.name, format === "png" ? "png" : "jpg"),
    uri: saved.uri,
    mimeType: `image/${format}`,
    size: new File(saved.uri).size ?? undefined,
    isImage: true,
    shrinkFirst: false,
  };
}

async function pickDocuments(): Promise<PickedFile[]> {
  const result = await DocumentPicker.getDocumentAsync({
    multiple: true,
    copyToCacheDirectory: true,
  });
  if (result.canceled) return [];
  return result.assets.map((asset) => ({
    name: asset.name || nameFromUri(asset.uri, "file"),
    uri: asset.uri,
    mimeType: asset.mimeType ?? "application/octet-stream",
    size: asset.size,
    isImage: asset.mimeType?.startsWith("image/") ?? false,
  }));
}
