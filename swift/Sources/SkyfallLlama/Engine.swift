//! Swift wrappers over llama.cpp: an engine, KV-cache sessions that can be
//! prefilled, cloned and scored, and one-turn replies with or without an image.
//!
//! This replaces the LiteRT-LM + Apple Core AI runtime of upstream Skyfall,
//! which needs macOS 27. llama.cpp runs the same Gemma 4 E2B on the GPU
//! through Metal, on macOS 14.
//!
//! All sessions share one llama context. A session is one sequence of its KV
//! cache, so cloning a session copies no tensors: the clone's sequence is
//! marked as sharing the source's cells. Handles are only touched from the
//! inference thread.

import CLlama
import Foundation

/// A Skyfall error carrying a human-readable message (the `anyhow::Error`
/// stand-in across the port).
public struct SkyfallError: Error, CustomStringConvertible {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
}

/// Cells in the KV cache, shared by every session and the reply in progress.
private let CONTEXT_CELLS: UInt32 = 16_384
private let BATCH_TOKENS: Int32 = 2_048
/// One image must fit in one physical batch: it is encoded non-causally.
private let UBATCH_TOKENS: Int32 = 1_024
/// Long-lived sessions (decide, shuffled, shortcuts, router, judge), their
/// clones and the reply.
private let SEQUENCES: Int32 = 16

/// Errors only, unless `SKYFALL_LLAMA_LOG` asks for everything.
private let logLevelWanted: ggml_log_level =
    ProcessInfo.processInfo.environment["SKYFALL_LLAMA_LOG"] == nil ? GGML_LOG_LEVEL_ERROR : GGML_LOG_LEVEL_DEBUG

private let backendReady: Void = {
    let callback: ggml_log_callback = { level, text, _ in
        guard let text, level.rawValue >= logLevelWanted.rawValue, level != GGML_LOG_LEVEL_CONT else { return }
        fputs(text, stderr)
    }
    llama_log_set(callback, nil)
    mtmd_helper_log_set(callback, nil)
    llama_backend_init()
}()

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// One loaded GGUF model, its context and, when a projector file is given,
/// its vision encoder. Sessions keep the engine alive.
public final class Engine {
    private let model: OpaquePointer
    fileprivate let context: OpaquePointer
    private let vocabulary: OpaquePointer
    private let vision: OpaquePointer?
    private var batch: llama_batch
    private var freeSlots: [llama_seq_id] = Array((0..<SEQUENCES).reversed())
    /// The token that opens a thinking channel; replies never start one.
    private var thinkingToken: llama_token?

    public var hasVision: Bool { vision != nil }

    public init(model path: String, projector: String?) throws {
        _ = backendReady

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 999
        guard let model = llama_model_load_from_file(path, modelParams) else {
            throw SkyfallError("llama.cpp could not load the model: \(path)")
        }

        var contextParams = llama_context_default_params()
        contextParams.n_ctx = CONTEXT_CELLS
        contextParams.n_batch = UInt32(BATCH_TOKENS)
        contextParams.n_ubatch = UInt32(UBATCH_TOKENS)
        contextParams.n_seq_max = UInt32(SEQUENCES)
        contextParams.kv_unified = true
        // Gemma's sliding-window layers must keep whole sequences to be cloned.
        contextParams.swa_full = true
        let threads = Int32(max(1, min(8, ProcessInfo.processInfo.activeProcessorCount / 2)))
        contextParams.n_threads = threads
        contextParams.n_threads_batch = threads
        guard let context = llama_init_from_model(model, contextParams) else {
            llama_model_free(model)
            throw SkyfallError("llama.cpp could not create a context for: \(path)")
        }

        var vision: OpaquePointer?
        if let projector {
            var visionParams = mtmd_context_params_default()
            visionParams.use_gpu = true
            visionParams.n_threads = threads
            visionParams.print_timings = false
            visionParams.warmup = false
            vision = mtmd_init_from_file(projector, model, visionParams)
            guard vision != nil else {
                llama_free(context)
                llama_model_free(model)
                throw SkyfallError("llama.cpp could not load the vision projector: \(projector)")
            }
        }

        self.model = model
        self.context = context
        self.vision = vision
        self.vocabulary = llama_model_get_vocab(model)
        self.batch = llama_batch_init(BATCH_TOKENS, 0, 1)

        let thinking = try tokenize("<|channel>", addSpecial: false)
        thinkingToken = thinking.count == 1 ? thinking[0] : nil
    }

    deinit {
        llama_batch_free(batch)
        if let vision { mtmd_free(vision) }
        llama_free(context)
        llama_model_free(model)
    }

    public func createSession() throws -> Session {
        Session(engine: self, slot: try takeSlot())
    }

    // -- KV cache ------------------------------------------------------------

    fileprivate func takeSlot() throws -> llama_seq_id {
        guard let slot = freeSlots.popLast() else {
            throw SkyfallError("no free KV cache sequence")
        }
        return slot
    }

    fileprivate func release(_ slot: llama_seq_id) {
        llama_memory_seq_rm(llama_get_memory(context), slot, -1, -1)
        freeSlots.append(slot)
    }

    fileprivate func copy(_ source: llama_seq_id, to destination: llama_seq_id) {
        llama_memory_seq_cp(llama_get_memory(context), source, destination, -1, -1)
    }

    // -- tokens --------------------------------------------------------------

    fileprivate func tokenize(_ text: String, addSpecial: Bool) throws -> [llama_token] {
        let length = Int32(text.utf8.count)
        var tokens = [llama_token](repeating: 0, count: Int(length) + 8)
        var count = llama_tokenize(vocabulary, text, length, &tokens, Int32(tokens.count), addSpecial, true)
        if count < 0 {
            tokens = [llama_token](repeating: 0, count: Int(-count))
            count = llama_tokenize(vocabulary, text, length, &tokens, Int32(tokens.count), addSpecial, true)
        }
        guard count >= 0 else { throw SkyfallError("llama.cpp could not tokenize the prompt") }
        return Array(tokens.prefix(Int(count)))
    }

    /// The UTF-8 bytes of one token; a character may span several tokens.
    private func bytes(of token: llama_token) -> [UInt8] {
        var buffer = [CChar](repeating: 0, count: 64)
        var count = llama_token_to_piece(vocabulary, token, &buffer, Int32(buffer.count), 0, false)
        if count < 0 {
            buffer = [CChar](repeating: 0, count: Int(-count))
            count = llama_token_to_piece(vocabulary, token, &buffer, Int32(buffer.count), 0, false)
        }
        return buffer.prefix(Int(max(0, count))).map { UInt8(bitPattern: $0) }
    }

    /// Decode `tokens` at the end of sequence `slot`; the last one gets logits.
    /// On failure the sequence is left as it was.
    fileprivate func decode(_ tokens: [llama_token], slot: llama_seq_id, at position: llama_pos) throws {
        var start = 0
        while start < tokens.count {
            let count = min(Int(BATCH_TOKENS), tokens.count - start)
            batch.n_tokens = Int32(count)
            for index in 0..<count {
                batch.token[index] = tokens[start + index]
                batch.pos[index] = position + llama_pos(start + index)
                batch.n_seq_id[index] = 1
                batch.seq_id[index]![0] = slot
                batch.logits[index] = start + index == tokens.count - 1 ? 1 : 0
            }
            let status = llama_decode(context, batch)
            guard status == 0 else {
                llama_memory_seq_rm(llama_get_memory(context), slot, position, -1)
                throw SkyfallError(
                    status == 1
                        ? "the request does not fit in the model's context"
                        : "llama.cpp could not decode (status \(status))"
                )
            }
            start += count
        }
    }

    /// One score per vocabulary entry, for the last decoded token.
    fileprivate func lastLogits() throws -> [Float] {
        guard let pointer = llama_get_logits_ith(context, -1) else {
            throw SkyfallError("llama.cpp returned no logits")
        }
        return Array(UnsafeBufferPointer(start: pointer, count: Int(llama_vocab_n_tokens(vocabulary))))
    }

    // -- replies -------------------------------------------------------------

    /// One user turn and the model's greedy reply, thinking off. `onPiece`
    /// gets each new piece of text on the calling thread. With `image`, the
    /// picture comes before the text, as in Gemma's chat template.
    public func reply(
        to text: String, image: String?, maxTokens: Int, onPiece: (String) -> Void
    ) throws {
        let slot = try takeSlot()
        defer { release(slot) }

        let marker = String(cString: mtmd_default_marker())
        let body = text.replacingOccurrences(of: marker, with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        var position: llama_pos = 0
        if let image {
            let prompt = "<|turn>user\n\(marker)\(body)<turn|>\n<|turn>model\n"
            position = try evaluate(prompt, image: image, slot: slot)
        } else {
            let tokens = try tokenize("<|turn>user\n\(body)<turn|>\n<|turn>model\n", addSpecial: true)
            try decode(tokens, slot: slot, at: 0)
            position = llama_pos(tokens.count)
        }

        var pending: [UInt8] = []
        for _ in 0..<maxTokens {
            var logits = try lastLogits()
            if let thinkingToken { logits[Int(thinkingToken)] = -.infinity }
            var best = 0
            for index in logits.indices where logits[index] > logits[best] { best = index }
            let token = llama_token(best)
            if llama_vocab_is_eog(vocabulary, token) { break }
            pending += bytes(of: token)
            let complete = pending.count - unfinishedTail(pending)
            if complete > 0 {
                onPiece(String(decoding: pending.prefix(complete), as: UTF8.self))
                pending.removeFirst(complete)
            }
            try decode([token], slot: slot, at: position)
            position += 1
        }
        if !pending.isEmpty { onPiece(String(decoding: pending, as: UTF8.self)) }
    }

    /// Encode the image and decode the whole prompt; returns the next position.
    private func evaluate(_ prompt: String, image: String, slot: llama_seq_id) throws -> llama_pos {
        guard let vision else {
            throw SkyfallError("the vision model is not installed (Settings › Models)")
        }
        let loaded = mtmd_helper_bitmap_init_from_file(vision, image, false, mtmd_helper_init_opt_default())
        guard let bitmap = loaded.bitmap else {
            throw SkyfallError("could not read the image: \(image)")
        }
        defer { mtmd_bitmap_free(bitmap) }
        guard let chunks = mtmd_input_chunks_init() else {
            throw SkyfallError("llama.cpp could not prepare the image")
        }
        defer { mtmd_input_chunks_free(chunks) }

        var bitmaps: [OpaquePointer?] = [bitmap]
        let tokenized = prompt.withCString { pointer -> Int32 in
            var input = mtmd_input_text(
                text: pointer, text_len: prompt.utf8.count, add_special: true, parse_special: true
            )
            return mtmd_tokenize(vision, chunks, &input, &bitmaps, 1)
        }
        guard tokenized == 0 else {
            throw SkyfallError("llama.cpp could not tokenize the image prompt (status \(tokenized))")
        }
        var next: llama_pos = 0
        let status = mtmd_helper_eval_chunks(vision, context, chunks, 0, slot, BATCH_TOKENS, true, &next)
        guard status == 0 else {
            throw SkyfallError("llama.cpp could not evaluate the image (status \(status))")
        }
        return next
    }
}

/// How many bytes at the end of `bytes` start a character that is not complete
/// yet. Anything else is passed on, a stray byte as U+FFFD.
private func unfinishedTail(_ bytes: [UInt8]) -> Int {
    for (back, byte) in bytes.reversed().prefix(3).enumerated() where byte & 0xC0 != 0x80 {
        let length = byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1
        return length > back + 1 ? back + 1 : 0
    }
    return 0
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

/// A KV-cache-backed session: prefill text, clone, score candidate strings.
public final class Session {
    private let engine: Engine
    private let slot: llama_seq_id
    private var position: llama_pos = 0
    /// The scores after the last prefill, which other sessions' work would
    /// otherwise overwrite.
    private var logits: [Float]?
    private var deleted = false

    fileprivate init(engine: Engine, slot: llama_seq_id) {
        self.engine = engine
        self.slot = slot
    }

    /// Prefill one UTF-8 text chunk into the session's KV cache.
    public func prefill(_ text: String) throws {
        let tokens = try engine.tokenize(text, addSpecial: position == 0)
        guard !tokens.isEmpty else { return }
        try engine.decode(tokens, slot: slot, at: position)
        position += llama_pos(tokens.count)
        logits = try engine.lastLogits()
    }

    /// A copy of this session's KV cache, for clone-and-score flows.
    public func clone() throws -> Session {
        let session = Session(engine: engine, slot: try engine.takeSlot())
        engine.copy(slot, to: session.slot)
        session.position = position
        session.logits = logits
        return session
    }

    /// Score every candidate string as the next token after the current KV
    /// state. The scores are logits: only their differences mean something,
    /// which is all a softmax over the candidates needs.
    public func score(targets: [String]) throws -> [Double] {
        guard let logits else { throw SkyfallError("nothing was prefilled to score against") }
        return try targets.map { target in
            let tokens = try engine.tokenize(target, addSpecial: false)
            guard tokens.count == 1 else {
                throw SkyfallError("\"\(target)\" is not a single token")
            }
            return Double(logits[Int(tokens[0])])
        }
    }

    /// Frees the KV cache sequence exactly once, whether called from deinit
    /// or from the inference thread's teardown.
    public func delete() {
        guard !deleted else { return }
        deleted = true
        engine.release(slot)
    }

    deinit { delete() }
}
