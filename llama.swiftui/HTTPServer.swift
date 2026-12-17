import Foundation
import Network

/// Minimal HTTP server that serves an OpenAI-compatible chat completions API
class HTTPServer {
    private var listener: NWListener?
    private let port: UInt16
    private weak var llamaState: LlamaState?
    private var localhostOnly: Bool = true
    private let maxRequestBytes = 4 * 1024 * 1024

    var isRunning: Bool { listener != nil }

    init(port: UInt16 = 8080) {
        self.port = port
    }

    func start(llamaState: LlamaState, localhostOnly: Bool = true) throws {
        self.llamaState = llamaState
        self.localhostOnly = localhostOnly
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        listener = try NWListener(using: params, on: NWEndpoint.Port(rawValue: port)!)
        listener?.newConnectionHandler = { [weak self] conn in
            self?.handleConnection(conn)
        }
        listener?.start(queue: .global(qos: .userInitiated))
        print("HTTP Server started on port \(port) (localhostOnly=\(localhostOnly))")
    }

    func stop() {
        listener?.cancel()
        listener = nil
        print("HTTP Server stopped")
    }

    func getLocalIP() -> String {
        var address = "127.0.0.1"
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        if getifaddrs(&ifaddr) == 0 {
            var ptr = ifaddr
            while ptr != nil {
                defer { ptr = ptr?.pointee.ifa_next }
                guard let interface = ptr?.pointee else { continue }
                let addrFamily = interface.ifa_addr.pointee.sa_family
                if addrFamily == UInt8(AF_INET) {
                    let name = String(cString: interface.ifa_name)
                    if name == "en0" || name == "en1" {
                        var hostname = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                        getnameinfo(interface.ifa_addr, socklen_t(interface.ifa_addr.pointee.sa_len),
                                    &hostname, socklen_t(hostname.count), nil, 0, NI_NUMERICHOST)
                        address = String(cString: hostname)
                    }
                }
            }
            freeifaddrs(ifaddr)
        }
        return address
    }

    private func isLoopback(_ endpoint: NWEndpoint) -> Bool {
        guard case .hostPort(let host, _) = endpoint else { return false }
        let desc = "\(host)"
        return desc == "127.0.0.1" ||
               desc.hasPrefix("127.") ||
               desc == "::1" ||
               desc.hasPrefix("::1%") ||
               desc.hasPrefix("::ffff:127.")
    }

    private func handleConnection(_ connection: NWConnection) {
        if localhostOnly && !isLoopback(connection.endpoint) {
            print("Rejected non-loopback connection from \(connection.endpoint)")
            connection.cancel()
            return
        }
        connection.start(queue: .global(qos: .userInitiated))
        receiveFullRequest(connection: connection, buffer: Data())
    }

    private func receiveFullRequest(connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self = self else {
                connection.cancel()
                return
            }
            if error != nil {
                connection.cancel()
                return
            }

            var accumulated = buffer
            if let data = data {
                accumulated.append(data)
            }

            if accumulated.count > self.maxRequestBytes {
                self.sendResponse(connection: connection, status: "413 Payload Too Large", body: "{\"error\":\"Request too large\"}", contentType: "application/json")
                return
            }

            let separator = Data("\r\n\r\n".utf8)
            if let headerRange = accumulated.range(of: separator) {
                let headerData = accumulated[..<headerRange.lowerBound]
                let headerString = String(data: headerData, encoding: .utf8) ?? ""
                let contentLength = self.parseContentLength(headerString)
                let bodySlice = accumulated[headerRange.upperBound...]

                if bodySlice.count >= contentLength || isComplete {
                    self.routeRequest(headerString: headerString, bodyData: Data(bodySlice), connection: connection)
                    return
                }
            } else if isComplete {
                self.sendResponse(connection: connection, status: "400 Bad Request", body: "{\"error\":\"Incomplete HTTP request\"}", contentType: "application/json")
                return
            }

            self.receiveFullRequest(connection: connection, buffer: accumulated)
        }
    }

    private func parseContentLength(_ headerString: String) -> Int {
        for line in headerString.components(separatedBy: "\r\n") {
            let lower = line.lowercased()
            if lower.hasPrefix("content-length:") {
                let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
                return Int(val) ?? 0
            }
        }
        return 0
    }

    private func routeRequest(headerString: String, bodyData: Data, connection: NWConnection) {
        let lines = headerString.components(separatedBy: "\r\n")
        guard let requestLine = lines.first else {
            sendResponse(connection: connection, status: "400 Bad Request", body: "{\"error\":\"Bad Request\"}", contentType: "application/json")
            return
        }

        let parts = requestLine.components(separatedBy: " ")
        guard parts.count >= 2 else {
            sendResponse(connection: connection, status: "400 Bad Request", body: "{\"error\":\"Bad Request\"}", contentType: "application/json")
            return
        }

        let method = parts[0]
        let path = parts[1].components(separatedBy: "?").first ?? parts[1]

        if method == "OPTIONS" {
            sendResponse(connection: connection, status: "200 OK", body: "", extraHeaders: [
                "Access-Control-Allow-Methods: GET, POST, OPTIONS",
                "Access-Control-Allow-Headers: Content-Type, Authorization"
            ])
            return
        }

        switch path {
        case "/", "/health":
            sendResponse(connection: connection, status: "200 OK", body: "{\"status\":\"ok\"}", contentType: "application/json")
        case "/v1/models", "/api/tags":
            handleModels(connection: connection)
        case "/v1/chat/completions":
            if method == "POST" {
                handleChatCompletion(bodyData: bodyData, connection: connection)
            } else {
                sendResponse(connection: connection, status: "405 Method Not Allowed", body: "{\"error\":\"Method Not Allowed\"}", contentType: "application/json")
            }
        default:
            sendResponse(connection: connection, status: "404 Not Found", body: "{\"error\":\"Not Found\"}", contentType: "application/json")
        }
    }

    private func handleModels(connection: NWConnection) {
        let response = """
        {"object":"list","data":[{"id":"local","object":"model","created":0,"owned_by":"local"}]}
        """
        sendResponse(connection: connection, status: "200 OK", body: response, contentType: "application/json")
    }

    private func extractText(from rawContent: Any?) -> String {
        if let str = rawContent as? String {
            return str
        }
        if let parts = rawContent as? [[String: Any]] {
            return parts.compactMap { part -> String? in
                if let text = part["text"] as? String { return text }
                return nil
            }.joined(separator: "\n")
        }
        return ""
    }

    private func handleChatCompletion(bodyData: Data, connection: NWConnection) {
        guard let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any],
              let messages = json["messages"] as? [[String: Any]] else {
            sendResponse(connection: connection, status: "400 Bad Request", body: "{\"error\":\"Invalid JSON\"}", contentType: "application/json")
            return
        }

        var prompt = ""
        let hasSystemMessage = messages.contains { ($0["role"] as? String) == "system" }
        if !hasSystemMessage {
            prompt += "<|im_start|>system\n/no_think\nBe concise and helpful.<|im_end|>\n"
        }
        for msg in messages {
            let role = msg["role"] as? String ?? "user"
            let content = extractText(from: msg["content"])
            prompt += "<|im_start|>\(role)\n\(content)<|im_end|>\n"
        }
        prompt += "<|im_start|>assistant\n"

        let maxTokens = (json["max_tokens"] as? Int) ?? (json["max_completion_tokens"] as? Int) ?? 2048
        let shouldStream = (json["stream"] as? Bool) ?? false
        let modelName = (json["model"] as? String) ?? "local"
        let completionId = "chatcmpl-\(UUID().uuidString.prefix(8))"
        let created = Int(Date().timeIntervalSince1970)

        Task {
            guard let llamaState = self.llamaState else {
                self.sendResponse(connection: connection, status: "500 Internal Server Error",
                                  body: "{\"error\":\"No model loaded\"}", contentType: "application/json")
                return
            }

            if shouldStream {
                let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
                if let headerBytes = headers.data(using: .utf8) {
                    connection.send(content: headerBytes, completion: .idempotent)
                }

                _ = await llamaState.completeForAPI(text: prompt, maxTokens: maxTokens) { piece in
                    let chunk: [String: Any] = [
                        "id": completionId,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": modelName,
                        "choices": [[
                            "index": 0,
                            "delta": ["content": piece],
                            "finish_reason": NSNull()
                        ]]
                    ]
                    if let chunkData = try? JSONSerialization.data(withJSONObject: chunk),
                       let chunkStr = String(data: chunkData, encoding: .utf8),
                       let sseData = "data: \(chunkStr)\n\n".data(using: .utf8) {
                        connection.send(content: sseData, completion: .idempotent)
                    }
                }

                let doneChunk: [String: Any] = [
                    "id": completionId,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": modelName,
                    "choices": [[
                        "index": 0,
                        "delta": [String: Any](),
                        "finish_reason": "stop"
                    ]]
                ]
                var tail = ""
                if let doneData = try? JSONSerialization.data(withJSONObject: doneChunk),
                   let doneStr = String(data: doneData, encoding: .utf8) {
                    tail += "data: \(doneStr)\n\n"
                }
                tail += "data: [DONE]\n\n"
                if let tailData = tail.data(using: .utf8) {
                    connection.send(content: tailData, completion: .contentProcessed { _ in
                        connection.cancel()
                    })
                } else {
                    connection.cancel()
                }
            } else {
                let result = await llamaState.completeForAPI(text: prompt, maxTokens: maxTokens)

                let responseJSON: [String: Any] = [
                    "id": completionId,
                    "object": "chat.completion",
                    "created": created,
                    "model": modelName,
                    "choices": [[
                        "index": 0,
                        "message": [
                            "role": "assistant",
                            "content": result
                        ],
                        "finish_reason": "stop"
                    ]]
                ]

                if let jsonData = try? JSONSerialization.data(withJSONObject: responseJSON),
                   let jsonString = String(data: jsonData, encoding: .utf8) {
                    self.sendResponse(connection: connection, status: "200 OK", body: jsonString, contentType: "application/json")
                } else {
                    self.sendResponse(connection: connection, status: "500 Internal Server Error",
                                      body: "{\"error\":\"Failed to serialize response\"}", contentType: "application/json")
                }
            }
        }
    }

    private func sendResponse(connection: NWConnection, status: String, body: String,
                              contentType: String = "text/plain", extraHeaders: [String] = []) {
        var headers = "HTTP/1.1 \(status)\r\n"
        headers += "Content-Type: \(contentType)\r\n"
        headers += "Content-Length: \(body.utf8.count)\r\n"
        headers += "Access-Control-Allow-Origin: *\r\n"
        headers += "Connection: close\r\n"
        for header in extraHeaders {
            headers += "\(header)\r\n"
        }
        headers += "\r\n"

        let responseData = (headers + body).data(using: .utf8)!
        connection.send(content: responseData, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }
}
