// Another program, for scripts/check_macos_keychain.py: it adds one item to
// the login keychain the way the keyring package does (a generic password
// with a service and an account, and no label), so that the item is this
// program's and not the checking Python's. To macOS that is what an item
// an earlier version of the Mac build wrote is: the build has no lasting
// identity, so each version is another program.
//
//   macos_keychain_probe <service> <account> <value>
//
// It prints the status macOS gave (0 is success) and reads nothing.
#include <CoreFoundation/CoreFoundation.h>
#include <Security/Security.h>
#include <stdio.h>
#include <string.h>

static CFStringRef text(const char *chars) {
    return CFStringCreateWithCString(NULL, chars, kCFStringEncodingUTF8);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: macos_keychain_probe <service> <account> <value>\n");
        return 2;
    }
    CFMutableDictionaryRef item = CFDictionaryCreateMutable(
        NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDataRef value = CFDataCreate(NULL, (const UInt8 *)argv[3], (CFIndex)strlen(argv[3]));
    CFDictionarySetValue(item, kSecClass, kSecClassGenericPassword);
    CFDictionarySetValue(item, kSecAttrService, text(argv[1]));
    CFDictionarySetValue(item, kSecAttrAccount, text(argv[2]));
    CFDictionarySetValue(item, kSecValueData, value);
    OSStatus status = SecItemAdd(item, NULL);
    printf("%d\n", (int)status);
    return status == 0 ? 0 : 1;
}
