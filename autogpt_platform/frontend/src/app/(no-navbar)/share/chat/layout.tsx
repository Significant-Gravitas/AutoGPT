import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Shared Chat - AutoGPT",
  description: "View shared chat conversation",
  robots: "noindex, nofollow",
};

export default function SharedChatLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return <>{children}</>;
}
