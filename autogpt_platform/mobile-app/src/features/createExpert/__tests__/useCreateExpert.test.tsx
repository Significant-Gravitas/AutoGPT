import { act, renderHook } from "@testing-library/react-native";
import { router } from "expo-router";
import { Alert } from "react-native";

import { firstChatAfterHire } from "@/features/marketplace/openExpertChat";
import { createExpert } from "@/lib/api/experts";

import { useCreateExpert } from "../useCreateExpert";

jest.mock("@tanstack/react-query", () => ({
  useQuery: () => ({
    data: [
      { category: "general", skills: [{ slug: "meeting-notes", title: "Meeting notes" }] },
    ],
  }),
}));
jest.mock("expo-router", () => ({
  router: { replace: jest.fn() },
  useNavigation: () => ({ isFocused: () => true }),
}));
jest.mock("@/features/marketplace/openExpertChat", () => ({ firstChatAfterHire: jest.fn() }));
jest.mock("@/lib/api/experts", () => ({
  createExpert: jest.fn(),
  expertKeys: { list: ["experts"] },
  starterSkillKeys: { list: ["starter-skills"] },
}));
jest.mock("@/lib/session", () => ({
  queryClient: { invalidateQueries: jest.fn() },
}));

test("reports a missed starter skill and opens the expert’s chat", async () => {
  const alert = jest.spyOn(Alert, "alert").mockImplementation(() => {});
  jest.mocked(createExpert).mockResolvedValue({
    expert: {
      id: "expert-1",
      name: "Mina",
      role: "Assistant",
      avatar_url: null,
      job_title: null,
      tagline: null,
      categories: [],
      last_run_at: null,
      last_run_status: null,
      schedules_paused_at: null,
      setup_status: "ready",
      source_template_id: null,
    },
    failed_attachments: [{ kind: "skill", id: "meeting-notes" }],
  });
  jest.mocked(firstChatAfterHire).mockResolvedValue("session-1");
  try {
    const { result } = await renderHook(useCreateExpert);
    await act(() => result.current.setName("Mina"));
    await act(() => result.current.create());

    expect(alert).toHaveBeenCalledWith("Some starter skills weren’t added", "Meeting notes");
    expect(createExpert).toHaveBeenCalledTimes(1);
    expect(firstChatAfterHire).toHaveBeenCalledWith("expert-1");
    expect(router.replace).toHaveBeenCalledWith("/chat/session-1");
  } finally {
    alert.mockRestore();
  }
});
