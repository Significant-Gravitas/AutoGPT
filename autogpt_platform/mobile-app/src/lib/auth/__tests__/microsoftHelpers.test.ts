import {
  base64URL,
  MICROSOFT_REDIRECT_URI,
  microsoftAuthorizeURL,
  microsoftTokenRequest,
  parseMicrosoftReturn,
  readIDToken,
} from "../microsoftHelpers";

describe("microsoftAuthorizeURL", () => {
  it("asks for a code with PKCE, the nonce's hash and an account choice", () => {
    const url = new URL(
      microsoftAuthorizeURL({
        clientID: "client-1",
        state: "state-1",
        nonceHash: "hash-1",
        codeChallenge: "challenge-1",
      }),
    );
    expect(url.origin + url.pathname).toBe(
      "https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
    );
    expect(Object.fromEntries(url.searchParams)).toEqual({
      client_id: "client-1",
      response_type: "code",
      response_mode: "query",
      redirect_uri: MICROSOFT_REDIRECT_URI,
      scope: "openid profile email",
      state: "state-1",
      nonce: "hash-1",
      code_challenge: "challenge-1",
      code_challenge_method: "S256",
      prompt: "select_account",
    });
  });
});

describe("microsoftTokenRequest", () => {
  it("swaps the code with the verifier and no secret", () => {
    const body = new URLSearchParams(
      microsoftTokenRequest({
        clientID: "client-1",
        code: "code/1+",
        codeVerifier: "verifier-1",
      }),
    );
    expect(Object.fromEntries(body)).toEqual({
      client_id: "client-1",
      grant_type: "authorization_code",
      code: "code/1+",
      redirect_uri: MICROSOFT_REDIRECT_URI,
      code_verifier: "verifier-1",
      scope: "openid profile email",
    });
  });
});

describe("parseMicrosoftReturn", () => {
  const back = (query: string) => `${MICROSOFT_REDIRECT_URI}?${query}`;

  it("takes the code for this sign-in", () => {
    expect(parseMicrosoftReturn(back("code=abc%2F1&state=s1"), "s1")).toEqual({
      code: "abc/1",
    });
  });

  it("refuses another sign-in's return", () => {
    expect(parseMicrosoftReturn(back("code=abc&state=other"), "s1")).toBeNull();
    expect(parseMicrosoftReturn(back("code=abc"), "s1")).toBeNull();
  });

  it("reads a declined consent as cancelled and any other error as a failure", () => {
    expect(parseMicrosoftReturn(back("error=access_denied&state=s1"), "s1")).toBe(
      "cancelled",
    );
    expect(
      parseMicrosoftReturn(back("error=invalid_request&state=s1"), "s1"),
    ).toBeNull();
  });

  it("ignores any other address", () => {
    expect(
      parseMicrosoftReturn("autogpt-app://integrations/oauth?code=a&state=s1", "s1"),
    ).toBeNull();
    expect(
      parseMicrosoftReturn(`${MICROSOFT_REDIRECT_URI}-x?code=a&state=s1`, "s1"),
    ).toBeNull();
  });
});

describe("readIDToken", () => {
  it("returns the ID token, or null without one", () => {
    expect(readIDToken({ id_token: "a.b.c" })).toBe("a.b.c");
    expect(readIDToken({ access_token: "x" })).toBeNull();
    expect(readIDToken(null)).toBeNull();
  });
});

describe("base64URL", () => {
  it("makes base64 URL-safe without padding", () => {
    expect(base64URL("a+b/c==")).toBe("a-b_c");
  });
});
