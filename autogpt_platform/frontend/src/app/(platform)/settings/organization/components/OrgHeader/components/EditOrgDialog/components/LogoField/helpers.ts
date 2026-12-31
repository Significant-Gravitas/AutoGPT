export const LOGO_TYPES = "image/png,image/jpeg,image/webp,image/gif";

const MAX_BYTES = 5 * 1024 * 1024;

// As the server checks it: by type and by ending.
export function logoProblem(file: File) {
  const isPicture =
    LOGO_TYPES.split(",").includes(file.type) &&
    /\.(png|jpe?g|webp|gif)$/i.test(file.name);
  if (!isPicture) return "Use a PNG, JPG, GIF or WebP.";
  if (file.size > MAX_BYTES) return "That picture is over 5 MB.";
  return null;
}
