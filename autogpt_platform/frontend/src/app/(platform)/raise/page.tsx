import { redirect } from "next/navigation";

interface Props {
  searchParams: Promise<{ role?: string | string[] }>;
}

// Creating an expert is a dialog on the team page now. Links to the page it
// used to have, `?role=` prefill included, open that dialog instead.
export default async function RaisePage({ searchParams }: Props) {
  const { role } = await searchParams;
  const params = new URLSearchParams({ create: "1" });
  if (typeof role === "string" && role) params.set("role", role);
  redirect(`/team?${params.toString()}`);
}
