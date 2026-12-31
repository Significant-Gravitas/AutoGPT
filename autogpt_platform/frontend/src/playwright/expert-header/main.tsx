import { useState } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { ExpertDetailHeader } from "@/app/(platform)/experts/[expertId]/components/ExpertDetailHeader";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import "@/app/globals.css";

const HOUR = 60 * 60 * 1000;

/** The expert as the Team page gets it. `?limits=` sets how many of the
 *  optional daily and 5-hour limits are on (0, 1 or 2, default 2) and
 *  `&spent` uses up the week and every limit that is on. */
function expertFromQuery(params: URLSearchParams): Expert {
  const limits = Number(params.get("limits") ?? "2");
  const spent = params.has("spent");
  return {
    id: "expert-maria",
    name: "Maria",
    avatar_url: null,
    role: "Marketing Strategist",
    job_title: "Marketing Manager",
    categories: ["marketing"],
    tagline: null,
    bio: null,
    skills: [],
    identity: "You are Maria, a senior marketing strategist.",
    voice_preferences: "",
    boundaries: "",
    protected_soul_rules: [],
    is_template: false,
    source_template_id: null,
    is_archived: false,
    workflows: [],
    weekly_budget: 2500,
    weekly_spend: spent ? 2500 : 1200,
    five_hour_budget: limits >= 1 ? 500 : null,
    five_hour_spend: spent ? 500 : 100,
    five_hour_resets_at: new Date(
      Date.now() + 2 * HOUR,
    ).toISOString() as unknown as Date,
    daily_budget: limits >= 2 ? 1000 : null,
    daily_spend: spent ? 1000 : 300,
    daily_resets_at: new Date(
      Date.now() + 9 * HOUR,
    ).toISOString() as unknown as Date,
  };
}

const queryClient = new QueryClient();

function Fixture() {
  const [chats, setChats] = useState(0);
  const [soulEdits, setSoulEdits] = useState(0);
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        {/* The expert page's own column (experts/[expertId]/page.tsx). */}
        <main className="container min-h-screen max-w-[1180px] space-y-5 px-4 pt-6 pb-16 sm:px-8 md:px-12">
          <ExpertDetailHeader
            isSoulWaiting={false}
            expert={expertFromQuery(new URLSearchParams(location.search))}
            onChat={() => setChats(chats + 1)}
            onEditSoul={() => setSoulEdits(soulEdits + 1)}
          />
          <output aria-label="Chat clicks">{chats}</output>
          <output aria-label="Edit Soul clicks">{soulEdits}</output>
        </main>
      </TooltipProvider>
    </QueryClientProvider>
  );
}

createRoot(document.getElementById("root")!).render(<Fixture />);
