import { expect, type Locator, type Page } from "@playwright/test";

// The publish dialog starts with the workflow's own image whenever it has one:
// an image provider makes one when the workflow is saved, and an install
// without a provider draws one. Its file input exists only while the list is
// empty; beside existing images, "Add image" opens a file chooser instead.
// Either way the upload lands after the images already there.
export async function addThumbnail(page: Page, dialog: Locator, file: string) {
  const emptyListInput = dialog.locator("#image-upload");
  const addImage = dialog.getByTestId("thumbnail-add-image");
  await expect(emptyListInput.or(addImage)).toBeAttached();
  const shown = await dialog
    .getByRole("button", { name: /^Select thumbnail \d+$/ })
    .count();

  if (shown === 0) {
    await emptyListInput.setInputFiles(file);
  } else {
    const chooser = page.waitForEvent("filechooser");
    await addImage.click();
    await (await chooser).setFiles(file);
  }

  await expect(
    dialog.getByTestId(`thumbnail-remove-${shown}`),
    "the uploaded thumbnail should appear before submitting",
  ).toBeVisible({ timeout: 15000 });
}
