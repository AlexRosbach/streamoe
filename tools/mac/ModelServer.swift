// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import Foundation

struct ChatLine: Identifiable {
    let id = UUID()
    let role: String
    var text: String
    var metrics: String?
    var complete = true
}

struct EngineStatus: Decodable {
    struct Info: Decodable {
        let model: String?
        let n_ctx: Int
        let cap_gib: Double?
        let precision: Int
        let kv_format: String
    }
    struct Memory: Decodable { let current_gib: Double? }
    let info: Info
    let memory: Memory
    let loaded: Bool?
    let residency_control: Bool?
    let keep_loaded: Bool?
    let idle_seconds: Int?
}

struct ServerError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

enum LocalService {
    private static let jobs = ["local.streamoe.chat", "local.streamoe.openwebui"]
    private static let domain = "gui/\(getuid())"
    private static func plist(_ job: String) -> URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/LaunchAgents/\(job).plist")
    }
    static var installed: Bool { jobs.allSatisfy { FileManager.default.fileExists(atPath: plist($0).path) } }
    static func setKeepLoaded(_ keep: Bool) throws {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/StreamOE", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data((keep ? "always\n" : "idle\n").utf8)
            .write(to: directory.appendingPathComponent("residency"), options: .atomic)
    }
    private static func launchctl(_ args: [String]) throws -> Int32 {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        process.arguments = args
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        return process.terminationStatus
    }
    static func change(running: Bool) async throws {
        try await Task.detached {
            let ordered = running ? jobs : Array(jobs.reversed())
            var changed: [String] = []
            do {
                for job in ordered {
                    let loaded = try launchctl(["print", "\(domain)/\(job)"]) == 0
                    if loaded == running { continue }
                    let args = running ? ["bootstrap", domain, plist(job).path] : ["bootout", "\(domain)/\(job)"]
                    var result = try launchctl(args)
                    // launchd may still be unloading a recently stopped agent.
                    if running {
                        for _ in 0..<8 where result != 0 {
                            try await Task.sleep(nanoseconds: 500_000_000)
                            result = try launchctl(args)
                        }
                    }
                    guard result == 0 else { throw ServerError(message: "Dienst konnte nicht geändert werden: \(job)") }
                    changed.append(job)
                }
            } catch {
                for job in changed.reversed() {
                    _ = try? launchctl(running ? ["bootout", "\(domain)/\(job)"] : ["bootstrap", domain, plist(job).path])
                }
                throw error
            }
        }.value
    }
}

struct ModelServer {
    let base: URL
    init(_ address: String) throws {
        guard let url = URL(string: address.trimmingCharacters(in: .whitespacesAndNewlines)),
              ["http", "https"].contains(url.scheme?.lowercased()), url.host != nil,
              url.user == nil, url.password == nil, url.query == nil, url.fragment == nil else {
            throw ServerError(message: "Bitte eine gültige API-Basis-URL eingeben.")
        }
        base = url
    }

    static var installedAddress: String {
        let path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/local.streamoe.openwebui.plist")
        let env = (NSDictionary(contentsOf: path)?["EnvironmentVariables"] as? [String: String]) ?? [:]
        var host = env["STREAMOE_BIND"] ?? "127.0.0.1"
        if host == "0.0.0.0" { host = "127.0.0.1" }
        return "http://\(host):\(env["STREAMOE_PORT"] ?? "8078")/v1"
    }

    private func get<T: Decodable>(_ path: String, as type: T.Type) async throws -> T {
        var request = URLRequest(url: base.appendingPathComponent(path))
        request.timeoutInterval = 10
        let (data, response) = try await URLSession.shared.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw ServerError(message: "Der Modellserver antwortet gerade nicht auf \(path).")
        }
        return try JSONDecoder().decode(type, from: data)
    }

    struct Entry: Decodable {
        let id: String
        let context_length: Int?
    }

    func availableModels() async throws -> [Entry] {
        struct Models: Decodable { let data: [Entry] }
        let models = try await get("models", as: Models.self)
        guard !models.data.isEmpty else { throw ServerError(message: "Kein Modell verfügbar.") }
        return models.data
    }

    func status() async throws -> EngineStatus { try await get("streamoe/status", as: EngineStatus.self) }

    struct Event: Decodable {
        struct Choice: Decodable {
            struct Delta: Decodable { let content: String? }
            let delta: Delta
            let finish_reason: String?
        }
        struct Usage: Decodable {
            struct Details: Decodable { let cached_tokens: Int? }
            let total_tokens: Int
            let completion_tokens: Int
            let prompt_tokens_details: Details?
        }
        struct Timings: Decodable { let predicted_per_second: Double? }
        struct Failure: Decodable { let message: String }
        let choices: [Choice]?
        let usage: Usage?
        let timings: Timings?
        let error: Failure?
    }

    @MainActor
    func stream(model: String, history: [ChatLine], key: String, limit: Int = 1024,
                receive: (Event) -> Void) async throws {
        var request = URLRequest(url: base.appendingPathComponent("chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = model.hasPrefix("qwen4-") ? 5400 : 1200
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": model, "messages": history.map { ["role": $0.role, "content": $0.text] },
            "prompt_cache_key": key, "stream": true, "stream_options": ["include_usage": true], "max_tokens": limit
        ])
        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            var data = Data()
            for try await byte in bytes { if data.count >= 8192 { break }; data.append(byte) }
            let detail = try? JSONDecoder().decode(Event.self, from: data)
            throw ServerError(message: detail?.error?.message ?? "Die Modellanfrage ist fehlgeschlagen.")
        }
        for try await line in bytes.lines where line.hasPrefix("data:") {
            try Task.checkCancellation()
            let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { return }
            let event = try JSONDecoder().decode(Event.self, from: Data(payload.utf8))
            if let error = event.error { throw ServerError(message: error.message) }
            receive(event)
        }
        throw ServerError(message: "Die Verbindung wurde vor dem Ende der Antwort geschlossen.")
    }
}
