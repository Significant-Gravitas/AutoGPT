export function getProviderLabels(
  fields: [
    string,
    { credentials_provider?: string[]; display_name?: string; title?: string },
  ][],
) {
  const choices = fields.filter(
    ([, schema]) => (schema.credentials_provider?.length ?? 0) > 1,
  );
  const labels = new Map<string, string>();
  if (choices.length > 1) {
    choices.forEach(([key, schema], index) => {
      const title = schema.display_name || schema.title;
      const label = `Provider ${index + 1} of ${choices.length}`;
      labels.set(key, title ? `${label} (${title})` : label);
    });
  }
  return labels;
}
