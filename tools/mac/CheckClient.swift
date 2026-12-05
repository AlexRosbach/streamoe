// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Build with ModelServer.swift to verify the app's network path against a running server.
import Foundation

@main struct CheckClient {
    @MainActor static func main() async throws {
        let server = try ModelServer(CommandLine.arguments.dropFirst().first ?? ModelServer.installedAddress)
        let ids = try await server.availableModels().map(\.id)
        let id = CommandLine.arguments.dropFirst(2).first ?? ids[0]
        guard ids.contains(id) else { throw ServerError(message: "Requested model is absent from discovery.") }
        let status = try await server.status()
        let key = UUID().uuidString
        let history = [ChatLine(role: "user", text: "What is six times seven? Reply only with the number.")]
        var text = ""
        var tokens: Int?
        try await server.stream(model: id, history: history, key: key, limit: 16) { event in
            text += event.choices?.first?.delta.content ?? ""
            if let usage = event.usage { tokens = usage.total_tokens }
        }
        guard text.trimmingCharacters(in: .whitespacesAndNewlines) == "42", let tokens else {
            throw ServerError(message: "Incorrect answer or missing stream usage.")
        }
        print("model=\(id) context=\(status.info.n_ctx) answer=\(text) total_tokens=\(tokens)")
    }
}
