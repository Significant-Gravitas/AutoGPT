import * as DocumentPicker from "expo-document-picker";
import { File } from "expo-file-system";
import { ImageManipulator, SaveFormat } from "expo-image-manipulator";
import * as ImagePicker from "expo-image-picker";

import { chooseAction } from "@/lib/actionMenu";

import {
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

export async function pickFrom(source: AttachSource, limit: number) {
  if (source === "files") return pickDocuments();
  const photos = source === "camera" ? await takePhoto() : await pickPhotos(limit);
  // One at a time: a phone holds a single full-size photo in memory more easily than ten.
  const shrunk: PickedFile[] = [];
  for (const photo of photos) shrunk.push(await shrinkPhoto(photo));
  return shrunk;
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
  return {
    name: asset.fileName || nameFromUri(asset.uri, "photo.jpg"),
    uri: asset.uri,
    mimeType: asset.mimeType ?? "image/jpeg",
    size: asset.fileSize,
    isImage: true,
  };
}

/**
 * A phone camera's photo runs to several megabytes, sometimes as HEIC: over
 * the size the model takes an image at, in a format it can't read, and slow
 * to send on a mobile network. Decoding it straight to a smaller size keeps
 * the full-size bitmap out of memory, and saving it again drops its EXIF
 * data, location included. A photo that won't decode goes as it is.
 */
async function shrinkPhoto(photo: PickedFile): Promise<PickedFile> {
  const format = shrinkFormat(photo.mimeType);
  if (!format) return photo;
  try {
    const context = ImageManipulator.manipulate(photo.uri, {
      maxWidth: MAX_PHOTO_SIDE,
      maxHeight: MAX_PHOTO_SIDE,
    });
    const image = await context.renderAsync();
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
    };
  } catch {
    return photo;
  }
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
