import Foundation

// ---------------------------------------------------------------------------
// AppleSpeechEngine — not available in this build.
//
// Upstream uses Apple's SpeechAnalyzer and DictationTranscriber, which need a
// newer macOS than this port targets. The type keeps its surface so that the
// session layer compiles unchanged; starting it fails with a message, and the
// app does not offer it (`VoiceEngineKind.available`). Parakeet and Qwen3-ASR
// work as upstream.
// ---------------------------------------------------------------------------

/// A speech recognition result from the Apple engine.
public struct AppleTranscriptionResult: Sendable {
    public let text: String
    public let isFinal: Bool

    public init(text: String, isFinal: Bool) {
        self.text = text
        self.isFinal = isFinal
    }
}

/// Voice activity state from the Apple SpeechDetector.
public enum AppleVoiceActivity: Sendable {
    case speech
    case nonSpeech
}

/// Errors specific to the Apple speech engine.
public enum AppleSpeechEngineError: Error {
    case notAvailable(String)
}

/// Upstream's Apple engine; `start` throws here.
public final class AppleSpeechEngine: @unchecked Sendable {
    public static let maxHints = 100

    public let name = "apple-speech-analyzer"
    private let baseHints: [String]
    private var hints: [String]
    private let lock = NSLock()

    public static func supportedLanguages() async -> [String] { [] }

    public init(language: String = "en-US", hints: [String] = []) {
        baseHints = Array(hints.prefix(Self.maxHints))
        self.hints = baseHints
    }

    /// Current merged hint list (visible to unit tests).
    var currentHints: [String] { withLock { hints } }

    /// Put the words on the screen ahead of the installed app names.
    public func updateScreenHints(_ screenTerms: [String]) {
        withLock {
            var seen = Set<String>()
            var merged: [String] = []
            for term in screenTerms + baseHints {
                let key = term.lowercased()
                guard !key.isEmpty, seen.insert(key).inserted else { continue }
                merged.append(term)
                if merged.count >= Self.maxHints { break }
            }
            hints = merged
        }
    }

    private func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    public var results: AsyncThrowingStream<AppleTranscriptionResult, Error> {
        AsyncThrowingStream { $0.finish() }
    }

    public var voiceActivity: AsyncThrowingStream<AppleVoiceActivity, Error> {
        AsyncThrowingStream { $0.finish() }
    }

    private var unavailable: AppleSpeechEngineError {
        .notAvailable("Apple speech recognition needs a newer macOS; choose Parakeet in Settings › Voice")
    }

    public func prepareAssets() async throws -> TimeInterval { throw unavailable }
    public func start() async throws { throw unavailable }
    public func analyze(samples: [Float]) {}
    public func stop() {}
}
