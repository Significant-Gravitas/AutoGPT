import { isOwnSite, parseUrl } from "@/lib/media-sources";
import { isLocalStoreMediaUrl } from "@/lib/store-media";

// The folders in `public` that hold experts' pictures, past and present.
const BUNDLED_PICTURE =
  /^\/(?:autogpt-characters|avatars|experts)(?:\/[A-Za-z0-9_-][A-Za-z0-9_.-]*)+\.(?:webp|png|jpe?g|gif|svg)$/;

/** A picture that ships with the app, or one uploaded or generated here. */
export function isKnownPicture(url: string): boolean {
  return BUNDLED_PICTURE.test(url) || isLocalStoreMediaUrl(url);
}

/** A picture kept on another site, reached over https. An address on our own
 *  site is a known picture or none. */
export function isOutsidePicture(url: string): boolean {
  const parsed = parseUrl(url);
  return (
    parsed !== null &&
    parsed.protocol === "https:" &&
    !parsed.username &&
    !parsed.password &&
    !isOwnSite(parsed)
  );
}
