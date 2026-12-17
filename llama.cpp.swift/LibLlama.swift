import Foundation
import llama

private final class LlamaLogBuffer {
    static let lock = NSLock()
    static var lines: [String] = []

    static func clear() {
        lock.lock()
        lines.removeAll()
        lock.unlock()
    }

    static func append(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        lock.lock()
        lines.append(trimmed)
        if lines.count > 16 {
            lines.removeFirst(lines.count - 16)
        }
        lock.unlock()
    }

    static func summary() -> String {
        lock.lock()
        let out = lines.suffix(6).joined(separator: " | ")
        lock.unlock()
        return out
    }
}

enum LlamaError: LocalizedError {
    case couldNotInitializeContext
    case fileMissing(String)
    case modelLoadFailed(String)
    case contextInitFailed(String)

    var errorDescription: String? {
        switch self {
        case .couldNotInitializeContext: return "Could not initialize llama context"
        case .fileMissing(let msg): return msg
        case .modelLoadFailed(let msg): return msg
        case .contextInitFailed(let msg): return msg
        }
    }
}

@discardableResult
func llama_batch_add(_ batch: OpaquePointer, _ id: llama_token, _ pos: llama_pos, _ seq_id: llama_seq_id, _ logits: Bool) -> Int32 {
    let idx = llama_batch_ext_add_token(batch, seq_id, id)
    if idx < 0 {
        return idx
    }
    var pos = pos
    llama_batch_ext_set_pos(batch, idx, &pos)
    llama_batch_ext_set_output_logits(batch, idx, logits)
    return idx
}

actor LlamaContext {
    private var model: OpaquePointer
    private var context: OpaquePointer
    private var vocab: OpaquePointer
    private var sampling: UnsafeMutablePointer<llama_sampler>
    private var batch: OpaquePointer
    private var tokens_list: [llama_token]
    var is_done: Bool = false

    /// This variable is used to store temporarily invalid cchars
    private var temporary_invalid_cchars: [CChar]

    var n_len: Int32 = 4096
    var n_cur: Int32 = 0

    var n_decode: Int32 = 0
    let activeCtx: UInt32
    let activeConfig: String

    init(model: OpaquePointer, context: OpaquePointer, configSummary: String) {
        self.model = model
        self.context = context
        self.activeCtx = llama_n_ctx(context)
        self.activeConfig = configSummary
        self.tokens_list = []
        self.batch = llama_batch_ext_init(context)
        self.temporary_invalid_cchars = []
        let sparams = llama_sampler_chain_default_params()
        self.sampling = llama_sampler_chain_init(sparams)
        llama_sampler_chain_add(self.sampling, llama_sampler_init_temp(0.4))
        llama_sampler_chain_add(self.sampling, llama_sampler_init_dist(1234))
        vocab = llama_model_get_vocab(model)
    }

    deinit {
        llama_sampler_free(sampling)
        llama_batch_ext_free(batch)
        llama_free(context)
        llama_model_free(model)
        llama_backend_free()
    }

    static func create_context(path: String) throws -> LlamaContext {
        guard FileManager.default.fileExists(atPath: path) else {
            throw LlamaError.fileMissing("Model file not found at \(path)")
        }

        let sizeMB = ((try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber)?.doubleValue ?? 0) / (1024.0 * 1024.0)

        LlamaLogBuffer.clear()
        let logCb: ggml_log_callback = { level, text, _ in
            guard let text else { return }
            if level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN {
                LlamaLogBuffer.append(String(cString: text))
            }
        }
        llama_log_set(logCb, nil)
        ggml_log_set(logCb, nil)

        llama_backend_init()

        // Try safest iOS/LiveContainer Metal + mmap configurations in order
        let loadAttempts: [(Bool, Int32)]
#if targetEnvironment(simulator)
        loadAttempts = [(true, 0), (false, 0)]
#else
        if sizeMB >= 2200 {
            loadAttempts = [
                (true, 99),
                (true, 24),
                (true, 16),
                (true, 0),
                (false, 24),
                (false, 0)
            ]
        } else {
            loadAttempts = [
                (true, 99),
                (true, 24),
                (false, 99),
                (true, 0)
            ]
        }
#endif

        var loadedModel: OpaquePointer? = nil
        var usedMmap = true
        var usedNgl: Int32 = 0

        for (useMmap, ngl) in loadAttempts {
            var model_params = llama_model_default_params()
            model_params.use_mmap = useMmap
            model_params.n_gpu_layers = ngl
            if let m = llama_model_load_from_file(path, model_params) {
                loadedModel = m
                usedMmap = useMmap
                usedNgl = ngl
                break
            }
            print("Model load failed for mmap=\(useMmap), ngl=\(ngl)")
        }

        guard let model = loadedModel else {
            let errDetail = LlamaLogBuffer.summary()
            throw LlamaError.modelLoadFailed(String(format: "llama_model_load_from_file failed (%.0f MB). llama log: %@", sizeMB, errDetail.isEmpty ? "(no log)" : errDetail))
        }

        let n_threads = max(1, min(6, ProcessInfo.processInfo.processorCount - 2))
        print("Using \(n_threads) threads")

        let ctxConfigs: [(UInt32, Bool)] = [
            (4096, true),
            (2048, true),
            (1024, true),
            (1024, false)
        ]

        var createdContext: OpaquePointer? = nil
        var usedQ8 = false
        for (ctxSize, useQ8KV) in ctxConfigs {
            var ctx_params = llama_context_default_params()
            ctx_params.n_ctx = ctxSize
            ctx_params.n_batch = 512
            ctx_params.n_threads = Int32(n_threads)
            ctx_params.n_threads_batch = Int32(n_threads)
            if useQ8KV {
                ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
                ctx_params.type_k = GGML_TYPE_Q8_0
                ctx_params.type_v = GGML_TYPE_Q8_0
            }
            if let ctx = llama_init_from_model(model, ctx_params) {
                createdContext = ctx
                usedQ8 = useQ8KV
                break
            }
        }

        guard let context = createdContext else {
            llama_model_free(model)
            let errDetail = LlamaLogBuffer.summary()
            throw LlamaError.contextInitFailed(String(format: "llama_init_from_model failed (%.0f MB, ngl=%d). llama log: %@", sizeMB, usedNgl, errDetail.isEmpty ? "(no log)" : errDetail))
        }

        let cfg = "ngl=\(usedNgl), mmap=\(usedMmap), ctx=\(llama_n_ctx(context)), q8kv=\(usedQ8)"
        return LlamaContext(model: model, context: context, configSummary: cfg)
    }

    func model_info() -> String {
        let result = UnsafeMutablePointer<Int8>.allocate(capacity: 256)
        result.initialize(repeating: Int8(0), count: 256)
        defer {
            result.deallocate()
        }

        let nChars = llama_model_desc(model, result, 256)
        let bufferPointer = UnsafeBufferPointer(start: result, count: Int(nChars))

        var SwiftString = ""
        for char in bufferPointer {
            SwiftString.append(Character(UnicodeScalar(UInt8(char))))
        }

        return SwiftString
    }

    func completion_init(text: String, maxTokens: Int32 = 2048) {
        is_done = false
        tokens_list = tokenize(text: text, add_bos: true, parse_special: true)
        temporary_invalid_cchars = []

        if tokens_list.isEmpty {
            is_done = true
            return
        }

        let n_ctx = Int(llama_n_ctx(context))
        let maxPromptTokens = max(1, n_ctx - 32)
        if tokens_list.count > maxPromptTokens {
            print("Warning: prompt (\(tokens_list.count) tok) exceeds context (\(n_ctx)); keeping last \(maxPromptTokens) tokens")
            tokens_list = Array(tokens_list.suffix(maxPromptTokens))
        }

        n_len = Int32(min(n_ctx, tokens_list.count + Int(max(1, maxTokens))))
        print("n_prompt = \(tokens_list.count), n_len = \(n_len), n_ctx = \(n_ctx)")

        let chunkSize = 512
        var offset = 0
        while offset < tokens_list.count {
            let end = min(offset + chunkSize, tokens_list.count)
            llama_batch_ext_clear(batch)
            for i in offset..<end {
                let isLast = (i == tokens_list.count - 1)
                let idx = llama_batch_add(batch, tokens_list[i], Int32(i), 0, isLast)
                if idx < 0 {
                    print("llama_batch_add() failed: \(idx)")
                    is_done = true
                    return
                }
            }
            if llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0 {
                print("llama_process() failed during prompt chunk at offset \(offset)")
                is_done = true
                return
            }
            offset = end
        }

        n_cur = Int32(tokens_list.count)
    }

    func completion_loop() -> String {
        var new_token_id: llama_token = 0

        new_token_id = llama_sampler_sample(sampling, context, -1)

        if llama_vocab_is_eog(vocab, new_token_id) || n_cur >= n_len {
            is_done = true
            let new_token_str = String(cString: temporary_invalid_cchars + [0])
            temporary_invalid_cchars.removeAll()
            return new_token_str
        }

        let new_token_cchars = token_to_piece(token: new_token_id)
        temporary_invalid_cchars.append(contentsOf: new_token_cchars)
        let new_token_str: String
        if let string = String(validatingUTF8: temporary_invalid_cchars + [0]) {
            temporary_invalid_cchars.removeAll()
            new_token_str = string
        } else if (0 ..< temporary_invalid_cchars.count).contains(where: {$0 != 0 && String(validatingUTF8: Array(temporary_invalid_cchars.suffix($0)) + [0]) != nil}) {
            let string = String(cString: temporary_invalid_cchars + [0])
            temporary_invalid_cchars.removeAll()
            new_token_str = string
        } else {
            new_token_str = ""
        }

        llama_batch_ext_clear(batch)
        llama_batch_add(batch, new_token_id, n_cur, 0, true)

        n_decode += 1
        n_cur    += 1

        if llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0 {
            print("failed to evaluate llama!")
            is_done = true
        }

        return new_token_str
    }

    func bench(pp: Int, tg: Int, pl: Int, nr: Int = 1) -> String {
        var pp_avg: Double = 0
        var tg_avg: Double = 0

        var pp_std: Double = 0
        var tg_std: Double = 0

        for _ in 0..<nr {
            llama_batch_ext_clear(batch)

            let n_tokens = pp

            for i in 0..<n_tokens {
                llama_batch_add(batch, 0, Int32(i), 0, i == n_tokens - 1)
            }

            llama_memory_clear(llama_get_memory(context), false)

            let t_pp_start = DispatchTime.now().uptimeNanoseconds / 1000

            if llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0 {
                print("llama_process() failed during prompt")
            }
            llama_synchronize(context)

            let t_pp_end = DispatchTime.now().uptimeNanoseconds / 1000

            llama_memory_clear(llama_get_memory(context), false)

            let t_tg_start = DispatchTime.now().uptimeNanoseconds / 1000

            for i in 0..<tg {
                llama_batch_ext_clear(batch)

                for j in 0..<pl {
                    llama_batch_add(batch, 0, Int32(i), Int32(j), true)
                }

                if llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0 {
                    print("llama_process() failed during text generation")
                }
                llama_synchronize(context)
            }

            let t_tg_end = DispatchTime.now().uptimeNanoseconds / 1000

            llama_memory_clear(llama_get_memory(context), false)

            let t_pp = Double(t_pp_end - t_pp_start) / 1000000.0
            let t_tg = Double(t_tg_end - t_tg_start) / 1000000.0

            let speed_pp = Double(pp)    / t_pp
            let speed_tg = Double(pl*tg) / t_tg

            pp_avg += speed_pp
            tg_avg += speed_tg

            pp_std += speed_pp * speed_pp
            tg_std += speed_tg * speed_tg

            print("pp \(speed_pp) t/s, tg \(speed_tg) t/s")
        }

        pp_avg /= Double(nr)
        tg_avg /= Double(nr)

        if nr > 1 {
            pp_std = sqrt(pp_std / Double(nr - 1) - pp_avg * pp_avg * Double(nr) / Double(nr - 1))
            tg_std = sqrt(tg_std / Double(nr - 1) - tg_avg * tg_avg * Double(nr) / Double(nr - 1))
        } else {
            pp_std = 0
            tg_std = 0
        }

        let model_desc     = model_info()
        let model_size     = String(format: "%.2f GiB", Double(llama_model_size(model)) / 1024.0 / 1024.0 / 1024.0)
        let model_n_params = String(format: "%.2f B", Double(llama_model_n_params(model)) / 1e9)
        let backend        = "Metal"
        let pp_avg_str     = String(format: "%.2f", pp_avg)
        let tg_avg_str     = String(format: "%.2f", tg_avg)
        let pp_std_str     = String(format: "%.2f", pp_std)
        let tg_std_str     = String(format: "%.2f", tg_std)

        var result = ""

        result += String("| model | size | params | backend | test | t/s |\n")
        result += String("| --- | --- | --- | --- | --- | --- |\n")
        result += String("| \(model_desc) | \(model_size) | \(model_n_params) | \(backend) | pp \(pp) | \(pp_avg_str) ± \(pp_std_str) |\n")
        result += String("| \(model_desc) | \(model_size) | \(model_n_params) | \(backend) | tg \(tg) | \(tg_avg_str) ± \(tg_std_str) |\n")

        return result
    }

    func clear() {
        tokens_list.removeAll()
        temporary_invalid_cchars.removeAll()
        llama_memory_clear(llama_get_memory(context), true)
    }

    private func tokenize(text: String, add_bos: Bool, parse_special: Bool = true) -> [llama_token] {
        let utf8Count = text.utf8.count
        let n_tokens = utf8Count + (add_bos ? 1 : 0) + 1
        let tokens = UnsafeMutablePointer<llama_token>.allocate(capacity: n_tokens)
        let tokenCount = llama_tokenize(vocab, text, Int32(utf8Count), tokens, Int32(n_tokens), add_bos, parse_special)

        var swiftTokens: [llama_token] = []
        if tokenCount > 0 {
            for i in 0..<tokenCount {
                swiftTokens.append(tokens[Int(i)])
            }
        }

        tokens.deallocate()

        return swiftTokens
    }

    /// - note: The result does not contain null-terminator
    private func token_to_piece(token: llama_token) -> [CChar] {
        let result = UnsafeMutablePointer<Int8>.allocate(capacity: 8)
        result.initialize(repeating: Int8(0), count: 8)
        defer {
            result.deallocate()
        }
        let nTokens = llama_token_to_piece(vocab, token, result, 8, 0, false)

        if nTokens < 0 {
            let newResult = UnsafeMutablePointer<Int8>.allocate(capacity: Int(-nTokens))
            newResult.initialize(repeating: Int8(0), count: Int(-nTokens))
            defer {
                newResult.deallocate()
            }
            let nNewTokens = llama_token_to_piece(vocab, token, newResult, -nTokens, 0, false)
            let bufferPointer = UnsafeBufferPointer(start: newResult, count: Int(nNewTokens))
            return Array(bufferPointer)
        } else {
            let bufferPointer = UnsafeBufferPointer(start: result, count: Int(nTokens))
            return Array(bufferPointer)
        }
    }
}
