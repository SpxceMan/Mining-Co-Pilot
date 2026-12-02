// api_service.dart
// -----------------
// Dedicated async HTTP network layer for the Mining Co-Pilot client.
// All API calls are centralized here; main.dart (UI) calls only these methods.
//
// SSE Protocol (Phase 2B — JSON-encoded to preserve Markdown newlines):
//   Token event : data: {"token": "<text>"}\n\n
//   End signal  : data: [DONE]\n\n
//
// Endpoints:
//   POST   /session                               → create session
//   GET    /sessions                              → list all sessions
//   GET    /session/{id}                          → fetch message history
//   GET    /session/{id}/stream?message=&namespace= → SSE AI response
//   POST   /upload?session_id=                   → multipart PDF upload
//   GET    /doc/{doc_id}/search?query=            → semantic search

import 'dart:async';
import 'dart:convert';
import 'package:flutter_dotenv/flutter_dotenv.dart';
import 'package:http/http.dart' as http;

// ---------------------------------------------------------------------------
// Data Models
// ---------------------------------------------------------------------------

class SessionSummary {
  final String id;
  final String title;
  final DateTime createdAt;

  SessionSummary({
    required this.id,
    required this.title,
    required this.createdAt,
  });

  factory SessionSummary.fromJson(Map<String, dynamic> json) => SessionSummary(
        id: json['session_id'] as String,
        title: json['title'] as String,
        createdAt: DateTime.tryParse(json['created_at'] as String? ?? '') ??
            DateTime.now(),
      );
}

class ApiChatMessage {
  final String id;
  final String role; // 'user' | 'assistant'
  final String content;
  final DateTime timestamp;

  ApiChatMessage({
    required this.id,
    required this.role,
    required this.content,
    required this.timestamp,
  });

  factory ApiChatMessage.fromJson(Map<String, dynamic> json) => ApiChatMessage(
        id: json['id'] as String,
        role: json['role'] as String,
        content: json['content'] as String,
        timestamp: DateTime.tryParse(json['timestamp'] as String? ?? '') ??
            DateTime.now(),
      );
}

class UploadResult {
  final String status;
  final String filename;
  final String namespace;
  final String docId;
  final int fileSizeBytes;
  final int chunkCount;
  final String message;

  UploadResult({
    required this.status,
    required this.filename,
    required this.namespace,
    required this.docId,
    required this.fileSizeBytes,
    required this.chunkCount,
    required this.message,
  });

  factory UploadResult.fromJson(Map<String, dynamic> json) => UploadResult(
        status: json['status'] as String,
        filename: json['filename'] as String,
        namespace: json['namespace'] as String,
        docId: json['doc_id'] as String,
        fileSizeBytes: json['file_size_bytes'] as int,
        chunkCount: (json['chunk_count'] as num?)?.toInt() ?? 0,
        message: json['message'] as String,
      );
}

class SearchResult {
  final String chunkId;
  final String content;
  final double score;
  final Map<String, String> metadata;

  SearchResult({
    required this.chunkId,
    required this.content,
    required this.score,
    required this.metadata,
  });

  factory SearchResult.fromJson(Map<String, dynamic> json) => SearchResult(
        chunkId: json['chunk_id'] as String,
        content: json['content'] as String,
        score: (json['score'] as num).toDouble(),
        metadata: (json['metadata'] as Map<String, dynamic>)
            .map((k, v) => MapEntry(k, v.toString())),
      );
}

// ---------------------------------------------------------------------------
// ApiService — singleton
// ---------------------------------------------------------------------------

class ApiService {
  ApiService._();
  static final ApiService instance = ApiService._();

  String get _baseUrl =>
      dotenv.env['API_BASE_URL'] ?? 'http://127.0.0.1:8000';

  Uri _uri(String path, [Map<String, String>? params]) {
    final uri = Uri.parse('$_baseUrl$path');
    return params != null ? uri.replace(queryParameters: params) : uri;
  }

  static const Duration _timeout = Duration(seconds: 10);

  // -------------------------------------------------------------------------
  // Session Management
  // -------------------------------------------------------------------------

  Future<SessionSummary> createSession() async {
    final res = await http
        .post(_uri('/session'), headers: {'Content-Type': 'application/json'})
        .timeout(_timeout);
    _assertOk(res);
    return SessionSummary.fromJson(
        jsonDecode(res.body) as Map<String, dynamic>);
  }

  Future<List<SessionSummary>> listSessions() async {
    final res = await http.get(_uri('/sessions')).timeout(_timeout);
    _assertOk(res);
    final list = jsonDecode(res.body) as List<dynamic>;
    return list
        .map((e) => SessionSummary.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  Future<List<ApiChatMessage>> getSessionHistory(String sessionId) async {
    final res =
        await http.get(_uri('/session/$sessionId')).timeout(_timeout);
    _assertOk(res);
    final list = jsonDecode(res.body) as List<dynamic>;
    return list
        .map((e) => ApiChatMessage.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  // -------------------------------------------------------------------------
  // SSE Streaming Chat
  //
  // Phase 2B Protocol — backend sends:
  //   data: {"token": "<markdown fragment>"}\n\n
  //   data: [DONE]\n\n
  //
  // We JSON-decode each `data:` line so multi-line Markdown tokens (headings,
  // bullet lists, code blocks) are never mangled by LineSplitter.
  // -------------------------------------------------------------------------

  /// Opens a streaming connection and yields decoded Markdown token strings.
  /// Pass [namespace] when a PDF has been uploaded in this session.
  Stream<String> streamMessage(
    String sessionId,
    String message, {
    String? namespace,
  }) async* {
    final params = <String, String>{'message': message};
    if (namespace != null && namespace.isNotEmpty) {
      params['namespace'] = namespace;
    }
    final url = _uri('/session/$sessionId/stream', params);

    final request = http.Request('GET', url);
    request.headers['Accept'] = 'text/event-stream';
    request.headers['Cache-Control'] = 'no-cache';

    final client = http.Client();
    // SSE buffer — we accumulate bytes until we find complete \n\n boundaries
    final StringBuffer sseBuffer = StringBuffer();

    try {
      final streamedResponse =
          await client.send(request).timeout(_timeout);
      if (streamedResponse.statusCode != 200) {
        client.close();
        throw Exception(
            'Stream error: HTTP ${streamedResponse.statusCode}');
      }

      await for (final raw in streamedResponse.stream
          .transform(utf8.decoder)) {
        sseBuffer.write(raw);
        final buffered = sseBuffer.toString();

        // SSE events are delimited by \n\n
        final events = buffered.split('\n\n');
        // The last element may be incomplete — keep it in the buffer
        sseBuffer.clear();
        sseBuffer.write(events.last);

        for (final event in events.sublist(0, events.length - 1)) {
          for (final line in event.split('\n')) {
            final trimmed = line.trim();
            if (!trimmed.startsWith('data: ')) continue;
            final payload = trimmed.substring(6).trim();

            if (payload == '[DONE]') return; // stream complete

            // JSON-decode to extract the token (preserves \n, \t, etc.)
            try {
              final decoded = jsonDecode(payload) as Map<String, dynamic>;
              final token = decoded['token'] as String? ?? '';
              if (token.isNotEmpty) yield token;
            } catch (_) {
              // Non-JSON legacy line — yield raw (graceful degradation)
              if (payload.isNotEmpty) yield payload;
            }
          }
        }
      }
    } finally {
      client.close();
    }
  }

  // -------------------------------------------------------------------------
  // Document Upload — multipart, works on Android + Web (file.bytes)
  // -------------------------------------------------------------------------

  /// POST /upload — uploads a PDF and returns namespace + doc_id.
  /// Pass [sessionId] so the backend binds the namespace to the session.
  Future<UploadResult> uploadPdf(
    String filename,
    List<int> bytes, {
    String? sessionId,
  }) async {
    final params = <String, String>{};
    if (sessionId != null && sessionId.isNotEmpty) {
      params['session_id'] = sessionId;
    }
    final request = http.MultipartRequest('POST', _uri('/upload', params));
    request.files.add(
      http.MultipartFile.fromBytes('file', bytes, filename: filename),
    );
    final streamed =
        await request.send().timeout(const Duration(seconds: 120));
    final res = await http.Response.fromStream(streamed);
    _assertOk(res);
    return UploadResult.fromJson(
        jsonDecode(res.body) as Map<String, dynamic>);
  }

  // -------------------------------------------------------------------------
  // Semantic Search
  // -------------------------------------------------------------------------

  Future<List<SearchResult>> searchDoc(String docId, String query) async {
    final res = await http
        .get(_uri('/doc/$docId/search', {'query': query}))
        .timeout(_timeout);
    _assertOk(res);
    final body = jsonDecode(res.body) as Map<String, dynamic>;
    final results = body['results'] as List<dynamic>;
    return results
        .map((e) => SearchResult.fromJson(e as Map<String, dynamic>))
        .toList();
  }

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------

  void _assertOk(http.Response res) {
    if (res.statusCode < 200 || res.statusCode >= 300) {
      throw Exception(
          'API error ${res.statusCode}: '
          '${res.body.substring(0, res.body.length.clamp(0, 300))}');
    }
  }
}
