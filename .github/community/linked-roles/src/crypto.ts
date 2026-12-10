const encoder = new TextEncoder();
const decoder = new TextDecoder();

export function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function base64UrlToBytes(text: string): Uint8Array {
  const padded = text.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((text.length + 3) % 4);
  return base64ToBytes(padded);
}

export function base64ToBytes(text: string): Uint8Array {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

export function randomToken(byteLength = 32): string {
  return bytesToBase64Url(crypto.getRandomValues(new Uint8Array(byteLength)));
}

export async function sha256Base64Url(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", encoder.encode(text));
  return bytesToBase64Url(new Uint8Array(digest));
}

// Imported keys are cached per isolate: importing is most of the CPU cost of
// a seal or a signature check.
const keyCache = new Map<string, Promise<CryptoKey>>();

function cachedKey(cacheKey: string, create: () => Promise<CryptoKey>): Promise<CryptoKey> {
  let key = keyCache.get(cacheKey);
  if (!key) {
    key = create();
    keyCache.set(cacheKey, key);
    key.catch(() => keyCache.delete(cacheKey));
  }
  return key;
}

function aesKey(secretBase64: string): Promise<CryptoKey> {
  return cachedKey(`aes:${secretBase64}`, async () => {
    const raw = base64ToBytes(secretBase64);
    if (raw.length !== 32) throw new Error("AES keys must be 32 random bytes, base64-encoded");
    return crypto.subtle.importKey("raw", raw, "AES-GCM", false, ["encrypt", "decrypt"]);
  });
}

// AES-256-GCM. `purpose` is bound in as additional data, so a value sealed for
// one purpose (the session cookie) can't be opened as another (a cached token).
export async function seal(secretBase64: string, purpose: string, plaintext: string): Promise<string> {
  const key = await aesKey(secretBase64);
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ciphertext = new Uint8Array(
    await crypto.subtle.encrypt(
      { name: "AES-GCM", iv, additionalData: encoder.encode(purpose) },
      key,
      encoder.encode(plaintext),
    ),
  );
  const sealed = new Uint8Array(iv.length + ciphertext.length);
  sealed.set(iv);
  sealed.set(ciphertext, iv.length);
  return bytesToBase64Url(sealed);
}

export async function unseal(secretBase64: string, purpose: string, sealed: string): Promise<string | null> {
  try {
    const key = await aesKey(secretBase64);
    const bytes = base64UrlToBytes(sealed);
    if (bytes.length < 13) return null;
    const plaintext = await crypto.subtle.decrypt(
      { name: "AES-GCM", iv: bytes.slice(0, 12), additionalData: encoder.encode(purpose) },
      key,
      bytes.slice(12),
    );
    return decoder.decode(plaintext);
  } catch {
    return null;
  }
}

function hexToBytes(hex: string): Uint8Array {
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) bytes[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return bytes;
}

// Checks GitHub's `X-Hub-Signature-256` header. `crypto.subtle.verify`
// compares in constant time.
export async function verifyGitHubSignature(
  secret: string,
  body: ArrayBuffer,
  header: string | null,
): Promise<boolean> {
  if (!secret || !header) return false;
  const match = /^sha256=([0-9a-f]{64})$/i.exec(header.trim());
  if (!match) return false;
  const key = await cachedKey(`hmac:${secret}`, () =>
    crypto.subtle.importKey("raw", encoder.encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["verify"]),
  );
  return crypto.subtle.verify("HMAC", key, hexToBytes(match[1]), body);
}

// Compares a presented bearer token with the configured one in constant time.
export async function tokensMatch(presented: string, expected: string): Promise<boolean> {
  if (!expected) return false;
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(presented)),
    crypto.subtle.digest("SHA-256", encoder.encode(expected)),
  ]);
  return crypto.subtle.timingSafeEqual(a, b);
}

// GitHub hands out App private keys as PKCS#1 ("BEGIN RSA PRIVATE KEY"), and
// WebCrypto imports only PKCS#8, so a PKCS#1 key is wrapped on import.
export function importRsaSigningKey(pem: string): Promise<CryptoKey> {
  return cachedKey(`rsa:${pem}`, async () => {
    const normalized = pem.replace(/\\n/g, "\n");
    const match = /-----BEGIN ((?:RSA )?PRIVATE KEY)-----([\s\S]+?)-----END \1-----/.exec(normalized);
    if (!match) throw new Error("GITHUB_APP_PRIVATE_KEY is not a PEM private key");
    const der = base64ToBytes(match[2].replace(/\s+/g, ""));
    const pkcs8 = match[1] === "RSA PRIVATE KEY" ? pkcs1ToPkcs8(der) : der;
    return crypto.subtle.importKey("pkcs8", pkcs8, { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" }, false, ["sign"]);
  });
}

function derLength(length: number): number[] {
  if (length < 0x80) return [length];
  const bytes: number[] = [];
  for (let n = length; n > 0; n >>= 8) bytes.unshift(n & 0xff);
  return [0x80 | bytes.length, ...bytes];
}

export function pkcs1ToPkcs8(pkcs1: Uint8Array): Uint8Array {
  const version = [0x02, 0x01, 0x00];
  // AlgorithmIdentifier: rsaEncryption (1.2.840.113549.1.1.1), NULL parameters.
  const algorithm = [0x30, 0x0d, 0x06, 0x09, 0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01, 0x05, 0x00];
  const octetHeader = [0x04, ...derLength(pkcs1.length)];
  const bodyLength = version.length + algorithm.length + octetHeader.length + pkcs1.length;
  const head = [0x30, ...derLength(bodyLength), ...version, ...algorithm, ...octetHeader];
  const out = new Uint8Array(head.length + pkcs1.length);
  out.set(head);
  out.set(pkcs1, head.length);
  return out;
}

export async function signRs256(pem: string, data: string): Promise<string> {
  const key = await importRsaSigningKey(pem);
  const signature = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", key, encoder.encode(data));
  return bytesToBase64Url(new Uint8Array(signature));
}

export function base64UrlJson(value: unknown): string {
  return bytesToBase64Url(encoder.encode(JSON.stringify(value)));
}
