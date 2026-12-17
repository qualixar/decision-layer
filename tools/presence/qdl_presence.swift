// qdl-presence: minimal macOS LocalAuthentication + Keychain .userPresence signer (STRAT-05).
// Invoked only by the local Decision Console for human-presence-bound trust anchors.

import Foundation
import LocalAuthentication
import Security

let keyTag = "ai.qualixar.decision-layer.presence.p256".data(using: .utf8)!

func fail(_ msg: String, code: Int32 = 2) -> Never {
    FileHandle.standardError.write(Data((msg + "\n").utf8))
    exit(code)
}

func base64PEM(spkiDER: Data) -> String {
    let b64 = spkiDER.base64EncodedString(options: [.lineLength64Characters, .endLineWithLineFeed])
    return "-----BEGIN PUBLIC KEY-----\n\(b64)\n-----END PUBLIC KEY-----\n"
}

func spkiFromRawX963(_ raw: Data) -> Data {
    // P-256 SubjectPublicKeyInfo DER header for 65-byte uncompressed EC point
    let header: [UInt8] = [
        0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86,
        0x48, 0xCE, 0x3D, 0x02, 0x01, 0x06, 0x08, 0x2A,
        0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x03,
        0x42, 0x00
    ]
    return Data(header) + raw
}

func findPrivateKey() -> SecKey? {
    let query: [String: Any] = [
        kSecClass as String: kSecClassKey,
        kSecAttrApplicationTag as String: keyTag,
        kSecAttrKeyType as String: kSecAttrKeyTypeECSECPrimeRandom,
        kSecReturnRef as String: true
    ]
    var item: CFTypeRef?
    let status = SecItemCopyMatching(query as CFDictionary, &item)
    if status == errSecSuccess, let ref = item {
        return (ref as! SecKey)
    }
    return nil
}

func enrollKey() -> SecKey {
    if let existing = findPrivateKey() {
        return existing
    }
    var err: Unmanaged<CFError>?
    guard let acl = SecAccessControlCreateWithFlags(
        kCFAllocatorDefault,
        kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
        [.userPresence],
        &err
    ) else {
        fail("PRESENCE_ACL_ERROR")
    }
    let attrs: [String: Any] = [
        kSecAttrKeyType as String: kSecAttrKeyTypeECSECPrimeRandom,
        kSecAttrKeySizeInBits as String: 256,
        kSecPrivateKeyAttrs as String: [
            kSecAttrIsPermanent as String: true,
            kSecAttrApplicationTag as String: keyTag,
            kSecAttrAccessControl as String: acl
        ]
    ]
    guard let priv = SecKeyCreateRandomKey(attrs as CFDictionary, &err) else {
        fail("PRESENCE_KEYGEN_FAILED")
    }
    return priv
}

func exportPublicPEM(_ priv: SecKey) -> String {
    guard let pub = SecKeyCopyPublicKey(priv) else { fail("PRESENCE_PUBKEY_FAILED") }
    var err: Unmanaged<CFError>?
    guard let raw = SecKeyCopyExternalRepresentation(pub, &err) as Data? else {
        fail("PRESENCE_PUBKEY_EXPORT_FAILED")
    }
    return base64PEM(spkiDER: spkiFromRawX963(raw))
}

func requirePresence(reason: String) {
    let ctx = LAContext()
    var authErr: NSError?
    guard ctx.canEvaluatePolicy(.deviceOwnerAuthentication, error: &authErr) else {
        fail("PRESENCE_UNAVAILABLE", code: 3)
    }
    let sem = DispatchSemaphore(value: 0)
    var ok = false
    ctx.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: reason) { success, _ in
        ok = success
        sem.signal()
    }
    sem.wait()
    if !ok {
        fail("PRESENCE_CANCELLED", code: 4)
    }
}

let args = CommandLine.arguments
if args.count < 2 {
    fail("Usage: qdl-presence enroll | sign --nonce N --digest D [--reason R] | status")
}

switch args[1] {
case "status":
    let ctx = LAContext()
    var err: NSError?
    let avail = ctx.canEvaluatePolicy(.deviceOwnerAuthentication, error: &err)
    let out: [String: Any] = ["available": avail, "enrolled": findPrivateKey() != nil]
    let data = try! JSONSerialization.data(withJSONObject: out)
    print(String(data: data, encoding: .utf8)!)

case "enroll":
    let key = enrollKey()
    let pem = exportPublicPEM(key)
    let out: [String: Any] = ["enrolled": true, "public_key_pem": pem]
    let data = try! JSONSerialization.data(withJSONObject: out)
    print(String(data: data, encoding: .utf8)!)

case "sign":
    var nonce = ""
    var digest = ""
    var reason = "Confirm Qualixar Decision Layer action"
    var i = 2
    while i < args.count {
        if args[i] == "--nonce", i + 1 < args.count { nonce = args[i + 1]; i += 2 }
        else if args[i] == "--digest", i + 1 < args.count { digest = args[i + 1]; i += 2 }
        else if args[i] == "--reason", i + 1 < args.count { reason = args[i + 1]; i += 2 }
        else { i += 1 }
    }
    if nonce.isEmpty || digest.isEmpty { fail("MISSING_NONCE_OR_DIGEST") }
    requirePresence(reason: reason)
    let key = enrollKey()
    let msg = Data("\(nonce)||\(digest)".utf8)
    var err: Unmanaged<CFError>?
    guard let sig = SecKeyCreateSignature(key, .ecdsaSignatureMessageX962SHA256, msg as CFData, &err) as Data? else {
        fail("PRESENCE_SIGN_FAILED", code: 5)
    }
    let out: [String: Any] = [
        "signature_b64": sig.base64EncodedString(),
        "public_key_pem": exportPublicPEM(key)
    ]
    let data = try! JSONSerialization.data(withJSONObject: out)
    print(String(data: data, encoding: .utf8)!)

default:
    fail("UNKNOWN_COMMAND")
}
