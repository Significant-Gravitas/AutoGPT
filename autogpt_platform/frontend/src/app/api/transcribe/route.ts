import { authTokenUnavailableResponse } from "@/lib/auth/server/authTokenUnavailableResponse";
import { getServerAuthToken } from "@/lib/auth/server/getServerAuthToken";
import { AuthTokenUnavailableError } from "@/lib/autogpt-server-api/helpers";
import { NextRequest, NextResponse } from "next/server";
import { UNREADABLE_RECORDING_CODE } from "./codes";

const DEFAULT_TRANSCRIPTION_API_BASE_URL = "https://api.openai.com/v1";
// OpenAI retires whisper-1 on 2027-02-26, so its own endpoint gets the new
// model. A custom OpenAI-compatible server (LocalAI, a self-hosted install)
// commonly serves only whisper-1, so it keeps that unless TRANSCRIPTION_MODEL
// says otherwise.
const DEFAULT_OPENAI_TRANSCRIPTION_MODEL = "gpt-transcribe";
const DEFAULT_CUSTOM_ENDPOINT_TRANSCRIPTION_MODEL = "whisper-1";
const MAX_FILE_SIZE = 25 * 1024 * 1024; // 25MB - the transcription API's limit
// The composer sends its current draft as `context`; it rides upstream as
// the transcription `prompt` so names already on screen are spelled the
// same way in the transcript. The model rejects a prompt over its length
// limit, so a long draft is trimmed from the front rather than sent whole.
const MAX_CONTEXT_CHARS = 800;
// The upstream answers 400 when it cannot decode the audio. The same bytes
// fail the same way every time, so the client offers a new recording, not a
// retry. Its own wording ("Invalid file format…") means nothing to the user.
const UNREADABLE_RECORDING_MESSAGE =
  "We couldn't read that recording. Try recording again.";

function getTranscriptionApiBaseUrl(): string {
  return (
    process.env.TRANSCRIPTION_API_BASE_URL ||
    process.env.OPENAI_API_BASE_URL ||
    DEFAULT_TRANSCRIPTION_API_BASE_URL
  ).replace(/\/+$/, "");
}

function getTranscriptionApiUrl(): string {
  return `${getTranscriptionApiBaseUrl()}/audio/transcriptions`;
}

function getTranscriptionModel(): string {
  if (process.env.TRANSCRIPTION_MODEL) {
    return process.env.TRANSCRIPTION_MODEL;
  }

  return usesDefaultOpenAIEndpoint()
    ? DEFAULT_OPENAI_TRANSCRIPTION_MODEL
    : DEFAULT_CUSTOM_ENDPOINT_TRANSCRIPTION_MODEL;
}

function getTranscriptionApiKey(): string | undefined {
  if (process.env.TRANSCRIPTION_API_KEY) {
    return process.env.TRANSCRIPTION_API_KEY;
  }

  return usesDefaultOpenAIEndpoint() ? process.env.OPENAI_API_KEY : undefined;
}

function usesDefaultOpenAIEndpoint(): boolean {
  return (
    getTranscriptionApiBaseUrl().toLowerCase() ===
    DEFAULT_TRANSCRIPTION_API_BASE_URL
  );
}

// The model reads the audio format from the filename, and gpt-transcribe
// refuses `.mpeg` and `.x-wav`, so those subtypes get their usual extension.
const EXTENSION_FOR_SUBTYPE: Record<string, string> = {
  mpeg: "mp3",
  "x-wav": "wav",
  wave: "wav",
};

function getExtensionFromMimeType(mimeType: string): string {
  const subtype = mimeType.split("/")[1]?.split(";")[0]?.trim().toLowerCase();
  if (!subtype) return "webm";
  return EXTENSION_FOR_SUBTYPE[subtype] ?? subtype;
}

export async function POST(request: NextRequest) {
  let token: string | null;
  try {
    token = await getServerAuthToken();
  } catch (error) {
    if (error instanceof AuthTokenUnavailableError) {
      return authTokenUnavailableResponse(error);
    }
    throw error;
  }

  if (!token) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const apiKey = getTranscriptionApiKey();

  if (!apiKey && usesDefaultOpenAIEndpoint()) {
    return NextResponse.json(
      { error: "OpenAI API key not configured" },
      { status: 401 },
    );
  }

  try {
    const formData = await request.formData();
    const audioFile = formData.get("audio");

    if (!audioFile || !(audioFile instanceof Blob)) {
      return NextResponse.json(
        { error: "No audio file provided" },
        { status: 400 },
      );
    }

    if (audioFile.size > MAX_FILE_SIZE) {
      return NextResponse.json(
        { error: "File too large. Maximum size is 25MB." },
        { status: 413 },
      );
    }

    const ext = getExtensionFromMimeType(audioFile.type);
    const upstreamFormData = new FormData();
    upstreamFormData.append("file", audioFile, `recording.${ext}`);
    upstreamFormData.append("model", getTranscriptionModel());

    const context = formData.get("context");
    const prompt =
      typeof context === "string"
        ? context.trim().slice(-MAX_CONTEXT_CHARS)
        : "";
    if (prompt) {
      upstreamFormData.append("prompt", prompt);
    }

    const headers = new Headers();
    if (apiKey) {
      headers.set("Authorization", `Bearer ${apiKey}`);
    }

    const response = await fetch(getTranscriptionApiUrl(), {
      method: "POST",
      headers,
      body: upstreamFormData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      console.error("Transcription API error:", errorData);
      if (response.status === 400) {
        return NextResponse.json(
          {
            error: UNREADABLE_RECORDING_MESSAGE,
            code: UNREADABLE_RECORDING_CODE,
          },
          { status: 400 },
        );
      }
      return NextResponse.json(
        { error: errorData.error?.message || "Transcription failed" },
        { status: response.status },
      );
    }

    const result = await response.json();
    return NextResponse.json({ text: result.text });
  } catch (error) {
    console.error("Transcription error:", error);
    return NextResponse.json(
      { error: "Failed to process audio" },
      { status: 500 },
    );
  }
}
