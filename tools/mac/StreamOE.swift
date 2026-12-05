// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import SwiftUI
import AppKit
import UniformTypeIdentifiers

enum Page: String, CaseIterable {
    case chat = "Chat", server = "Modellserver"
    var icon: String { self == .chat ? "bubble.left" : "externaldrive" }
}

@MainActor final class Session: ObservableObject {
    @Published var page = Page.chat
    @Published var address = UserDefaults.standard.string(forKey: "apiAddress") ?? ModelServer.installedAddress
    @Published var model = ""
    @Published var models: [String] = []
    @Published var contexts: [String: Int] = [:]
    @Published var status: EngineStatus?
    @Published var lines: [ChatLine] = []
    @Published var draft = ""
    @Published var notice: String?
    @Published var running = false
    @Published var checking = false
    @Published var usedTokens = 0
    @Published private(set) var keepLoaded = true
    private var history: [ChatLine] = []
    private var key = UUID().uuidString
    private var generation: Task<Void, Never>?
    var displayModel: String {
        guard let bits = status?.info.precision, model.hasSuffix("-4bit") else { return model }
        return String(model.dropLast(5)) + " · \(bits) Bit"
    }

    func refresh() async {
        guard !running, !checking else { return }
        checking = true
        defer { checking = false }
        let value = address
        do {
            let server = try ModelServer(value)
            let entries = try await server.availableModels()
            let ids = entries.map(\.id)
            let engine = try? await server.status()
            guard value == address else { return }
            models = ids
            contexts = entries.reduce(into: [:]) { $0[$1.id] = $1.context_length }
            if !ids.contains(model) {
                let saved = UserDefaults.standard.string(forKey: "chatModel@" + value)
                model = saved.flatMap { ids.contains($0) ? $0 : nil } ?? ids[0]
            }
            status = engine
            keepLoaded = engine?.keep_loaded ?? true
            notice = engine == nil ? "Modell erreichbar. Laufzeitdaten derzeit nicht verfügbar." : nil
        } catch {
            guard value == address else { return }
            model = ""; models = []; status = nil; notice = error.localizedDescription
        }
    }

    func connect(_ value: String) async {
        guard !running, !checking else { return }
        do { _ = try ModelServer(value) } catch { notice = error.localizedDescription; return }
        if address != value {
            clear(); address = value; model = ""; status = nil
            UserDefaults.standard.set(value, forKey: "apiAddress")
        }
        await refresh()
    }

    func clear() {
        guard !running else { return }
        history = []; lines = []; draft = ""; key = UUID().uuidString; usedTokens = 0; notice = nil
    }

    func selectModel(_ id: String) {
        guard !running, !checking, models.contains(id), id != model else { return }
        model = id
        key = UUID().uuidString
        usedTokens = 0
        UserDefaults.standard.set(id, forKey: "chatModel@" + address)
    }

    func send() {
        let prompt = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !model.isEmpty, !running else { return }
        let user = ChatLine(role: "user", text: prompt)
        let messages = history + [user]
        lines += [user, ChatLine(role: "assistant", text: "", complete: false)]
        draft = ""; notice = nil; running = true
        generation = Task {
            defer { running = false; generation = nil }
            do {
                let server = try ModelServer(address)
                try await server.stream(model: model, history: messages, key: key) { event in
                    let index = self.lines.count - 1
                    if let text = event.choices?.first?.delta.content { self.lines[index].text += text }
                    if let u = event.usage {
                        self.usedTokens = u.total_tokens
                        let rate = event.timings?.predicted_per_second.map { String(format: "%.2f Tok/s", $0) }
                        let cached = u.prompt_tokens_details?.cached_tokens ?? 0
                        self.lines[index].metrics = (["\(u.completion_tokens) Ausgabetokens"] +
                            [rate, cached > 0 ? "\(cached) wiederverwendet" : nil].compactMap { $0 }).joined(separator: " · ")
                    }
                }
                let last = lines.count - 1
                lines[last].complete = true
                history = messages + [lines[last]]
                status = try? await server.status()
            } catch {
                notice = Task.isCancelled ? "Anfrage abgebrochen." : error.localizedDescription
                if lines.last?.text.isEmpty == true { lines.removeLast(2) }
                else { lines[lines.count - 1].metrics = "Unvollständige Antwort" }
                draft = prompt
            }
        }
    }

    func stop() { generation?.cancel() }

    func setKeepLoaded(_ value: Bool) {
        guard address == ModelServer.installedAddress, status?.residency_control == true else { return }
        do {
            try LocalService.setKeepLoaded(value)
            keepLoaded = value
        } catch { notice = error.localizedDescription }
    }

    func changeService(running desired: Bool) async {
        guard !running, !checking, address == ModelServer.installedAddress, LocalService.installed else { return }
        checking = true
        do {
            try await LocalService.change(running: desired)
            if desired {
                for _ in 0..<20 {
                    if (try? await ModelServer(address).availableModels()) != nil { break }
                    try await Task.sleep(nanoseconds: 500_000_000)
                }
            }
            checking = false
            if desired { await refresh() }
            else { status = nil; model = ""; models = []; notice = "Modellserver angehalten." }
        } catch { checking = false; notice = error.localizedDescription }
    }
}

struct MainWindow: View {
    @ObservedObject var s: Session
    @State private var address = ""
    @State private var confirmClear = false
    @State private var confirmStop = false
    @State private var choosingLog = false
    var body: some View {
        NavigationSplitView {
            VStack(alignment: .leading) {
                ForEach(Page.allCases, id: \.self) { item in
                    Button { s.page = item } label: {
                        Label(item.rawValue, systemImage: item.icon)
                            .frame(maxWidth: .infinity, alignment: .leading).padding(8)
                            .background(s.page == item ? Color.accentColor.opacity(0.15) : .clear,
                                        in: RoundedRectangle(cornerRadius: 7))
                    }.buttonStyle(.plain)
                }
                Spacer()
                Label(s.model.isEmpty ? "Nicht verbunden" : "Modell erreichbar", systemImage: "circle.fill")
                    .foregroundStyle(s.model.isEmpty ? Color.secondary : Color.green).font(.caption)
            }.padding(12).navigationSplitViewColumnWidth(min: 140, ideal: 175).navigationTitle("StreamOE")
        } detail: {
            VStack(alignment: .leading, spacing: 0) {
                if s.page == .chat { chat } else { server }
                if let notice = s.notice { Text(notice).font(.callout).textSelection(.enabled).padding(12) }
            }
            .navigationTitle(s.page.rawValue)
            .toolbar {
                if s.page == .chat {
                    Button { if s.lines.isEmpty { s.clear() } else { confirmClear = true } }
                    label: { Label("Neuer Chat", systemImage: "square.and.pencil") }.disabled(s.running)
                }
            }
        }
        .frame(minWidth: 650, minHeight: 450)
        .onAppear { address = s.address }
        .task { await s.refresh() }
        .confirmationDialog("Aktuellen Chat verwerfen?", isPresented: $confirmClear) {
            Button("Neuen Chat beginnen", role: .destructive) { s.clear() }
        }
        .confirmationDialog("Modellserver für alle verbundenen Clients anhalten?", isPresented: $confirmStop) {
            Button("Server anhalten", role: .destructive) { Task { await s.changeService(running: false) } }
        }
        .fileImporter(isPresented: $choosingLog, allowedContentTypes: [.plainText, .text, .log], allowsMultipleSelection: false) { result in
            do {
                guard let url = try result.get().first else { return }
                let scoped = url.startAccessingSecurityScopedResource()
                defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                let file = try FileHandle(forReadingFrom: url)
                defer { try? file.close() }
                let data = try file.read(upToCount: 1_048_577) ?? Data()
                guard data.count <= 1_048_576, let content = String(data: data, encoding: .utf8) else {
                    throw ServerError(message: "Bitte einen UTF-8-Textauszug bis 1 MiB auswählen.")
                }
                if !s.draft.isEmpty { s.draft += "\n" }
                s.draft += content
            } catch { s.notice = error.localizedDescription }
        }
    }

    var chat: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                if s.models.count > 1 {
                    Picker("Modell", selection: Binding(get: { s.model }, set: s.selectModel)) {
                        ForEach(s.models, id: \.self) { Text($0).tag($0) }
                    }.fixedSize().disabled(s.running || s.checking)
                } else {
                    Text(s.model.isEmpty ? "Kein Modell verbunden" : s.displayModel).lineLimit(1)
                }
                Spacer()
                if let n = s.contexts[s.model] ?? s.status?.info.n_ctx { Text("Kontext \(s.usedTokens) / \(n)").monospacedDigit() }
            }.font(.caption).foregroundStyle(.secondary)
            Divider()
            ScrollViewReader { reader in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 17) {
                        if s.lines.isEmpty {
                            Text("Nachricht schreiben oder Log-Auszug einfügen.").foregroundStyle(.secondary).padding(.top, 16)
                        }
                        ForEach(s.lines) { line in
                            VStack(alignment: .leading, spacing: 5) {
                                Text(line.role == "user" ? "Du" : "StreamOE").font(.headline)
                                if line.text.isEmpty && !line.complete { ProgressView().controlSize(.small) }
                                else if line.role == "user" && line.text.utf8.count > 4096 {
                                    DisclosureGroup("Lange Eingabe anzeigen") { Text(verbatim: line.text).textSelection(.enabled) }
                                } else { Text(verbatim: line.text).textSelection(.enabled) }
                                if let m = line.metrics { Text(m).font(.caption).foregroundStyle(.secondary) }
                            }.frame(maxWidth: .infinity, alignment: .leading)
                        }
                        Color.clear.frame(height: 1).id("end")
                    }
                }.onChange(of: s.lines.last?.text.count) { _ in reader.scrollTo("end", anchor: .bottom) }
            }
            Divider()
            TextEditor(text: $s.draft).font(.body).frame(minHeight: 52, maxHeight: 92)
                .accessibilityLabel("Nachricht")
            HStack {
                Button { choosingLog = true } label: { Label("Textdatei einfügen", systemImage: "paperclip") }
                    .disabled(s.running)
                Spacer()
                if s.running { Button("Abbrechen") { s.stop() } }
                else { Button("Senden") { s.send() }.keyboardShortcut(.return, modifiers: .command)
                    .disabled(s.model.isEmpty || s.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) }
            }
        }.padding(18)
    }

    var server: some View {
        Form {
            Section("OpenAI-kompatible API") {
                TextField("Basis-URL", text: $address).textFieldStyle(.roundedBorder)
                Button("Verbinden") { Task { await s.connect(address) } }.disabled(s.checking || s.running)
                if !s.model.isEmpty { LabeledContent("API-Modell-ID", value: s.model) }
            }
            Section("Laufzeit") {
                if let x = s.status {
                    if let name = x.info.model { LabeledContent("Aktive Engine", value: name) }
                    if let loaded = x.loaded { LabeledContent("Modell", value: loaded ? "Geladen" : "Bei Bedarf") }
                    LabeledContent("Kontextfenster", value: "\(x.info.n_ctx) Tokens")
                    LabeledContent("Experten", value: "\(x.info.precision) Bit")
                    LabeledContent("Kontextspeicher", value: x.info.kv_format)
                    if let cap = x.info.cap_gib { LabeledContent("Engine-Limit", value: String(format: "%.1f GiB", cap)) }
                    if let ram = x.memory.current_gib { LabeledContent("Prozessspeicher", value: String(format: "%.2f GiB", ram)) }
                }
                Button("Status aktualisieren") { Task { await s.refresh() } }.disabled(s.checking || s.running)
            }
            if s.address == ModelServer.installedAddress && LocalService.installed {
                Section("Lokaler Dienst") {
                    if s.status?.residency_control == true {
                        Toggle("Modell geladen lassen", isOn: Binding(get: { s.keepLoaded }, set: s.setKeepLoaded))
                        let minutes = (s.status?.idle_seconds ?? 600) / 60
                        Text("Ausgeschaltet wird der Speicher nach \(minutes) Minuten Leerlauf freigegeben. Die nächste Anfrage lädt das Modell wieder.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    HStack {
                        Button("Starten") { Task { await s.changeService(running: true) } }
                        Button("Anhalten") { confirmStop = true }
                    }.disabled(s.running || s.checking)
                }
            }
        }.formStyle(.grouped).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .task {
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 15_000_000_000) } catch { return }
                await s.refresh()
            }
        }
    }
}

@main struct StreamOEApp: App {
    @StateObject private var session = Session()
    @Environment(\.openWindow) private var openWindow
    private func show(_ page: Page) {
        session.page = page
        openWindow(id: "main")
        NSApp.activate(ignoringOtherApps: true)
    }
    var body: some Scene {
        Window("StreamOE", id: "main") { MainWindow(s: session) }.defaultSize(width: 940, height: 640)
        MenuBarExtra("StreamOE", systemImage: "cpu") {
            Button("Chat öffnen") { show(.chat) }
            Button("Modellserver anzeigen") { show(.server) }
            Button("API-Adresse kopieren") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(session.address, forType: .string)
            }
            Divider()
            Button("App beenden") { NSApp.terminate(nil) }
        }
    }
}
