// main.dart — Mining Co-Pilot Flutter Client
// Phase 2B: JSON-SSE streaming, namespace passthrough, real AI backend.

import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter_dotenv/flutter_dotenv.dart';
import 'package:flutter_markdown/flutter_markdown.dart';
import 'package:file_picker/file_picker.dart';
import 'package:http/http.dart' as http;
import 'services/api_service.dart';

// ---------------------------------------------------------------------------
// Entry point — load .env BEFORE runApp
// ---------------------------------------------------------------------------

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await dotenv.load(fileName: '.env');
  runApp(const MiningCoPilotApp());
}

// ---------------------------------------------------------------------------
// App Root
// ---------------------------------------------------------------------------

class MiningCoPilotApp extends StatelessWidget {
  const MiningCoPilotApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Mining Co-Pilot',
      debugShowCheckedModeBanner: false,
      themeMode: ThemeMode.dark,
      darkTheme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF0F172A),
        cardColor: const Color(0xFF1E293B),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF38BDF8),
          secondary: Color(0xFF818CF8),
          surface: Color(0xFF1E293B),
        ),
        appBarTheme: const AppBarTheme(
          backgroundColor: Color(0xFF1E293B),
          elevation: 0,
          centerTitle: false,
          titleTextStyle: TextStyle(
            fontSize: 18,
            fontWeight: FontWeight.bold,
            color: Colors.white,
            letterSpacing: 0.5,
          ),
        ),
      ),
      home: const ChatScreen(),
    );
  }
}

// ---------------------------------------------------------------------------
// Local Models
// ---------------------------------------------------------------------------

class ChatMessageItem {
  final String id;
  final String role; // 'user' | 'assistant'
  String content; // mutable so streaming can append in-place
  final DateTime timestamp;

  ChatMessageItem({
    required this.id,
    required this.role,
    required this.content,
    required this.timestamp,
  });

  factory ChatMessageItem.fromApi(ApiChatMessage m) => ChatMessageItem(
        id: m.id,
        role: m.role,
        content: m.content,
        timestamp: m.timestamp,
      );
}

class SessionItem {
  final String id;
  final String title;
  final DateTime date;

  SessionItem({required this.id, required this.title, required this.date});

  factory SessionItem.fromApi(SessionSummary s) =>
      SessionItem(id: s.id, title: s.title, date: s.createdAt);
}

// ---------------------------------------------------------------------------
// ChatScreen
// ---------------------------------------------------------------------------

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final _api = ApiService.instance;
  final TextEditingController _inputController = TextEditingController();
  final ScrollController _scrollController = ScrollController();

  String? _currentSessionId;
  String? _currentNamespace; // Pinecone namespace from latest PDF upload in this session
  bool _isAiResponding = false;
  bool _isUploadingPdf = false;
  bool _isLoadingSessions = false;
  bool _isLoadingHistory = false;

  final List<SessionItem> _sessions = [];
  final List<ChatMessageItem> _messages = [];

  // The index in _messages that holds the currently-streaming AI bubble.
  int? _streamingBubbleIndex;

  @override
  void initState() {
    super.initState();
    _bootstrap();
  }

  @override
  void dispose() {
    _inputController.dispose();
    _scrollController.dispose();
    super.dispose();
  }

  // ---------------------------------------------------------------------------
  // Bootstrap: load sessions list, then auto-create first session if empty
  // ---------------------------------------------------------------------------

  Future<void> _bootstrap() async {
    setState(() => _isLoadingSessions = true);
    try {
      final sessions = await _api.listSessions();
      setState(() {
        _sessions
          ..clear()
          ..addAll(sessions.map(SessionItem.fromApi));
      });
      if (_sessions.isNotEmpty) {
        await _switchToSession(_sessions.first.id);
      } else {
        await _handleNewChat(closeDrawer: false);
      }
    } catch (e) {
      // Backend unreachable — show welcome message in an ephemeral local session
      _showOfflineWelcome();
    } finally {
      setState(() => _isLoadingSessions = false);
    }
  }

  void _showOfflineWelcome() {
    setState(() {
      _currentSessionId = 'local-session';
      _messages
        ..clear()
        ..add(ChatMessageItem(
          id: 'welcome',
          role: 'assistant',
          content:
              '👋 **Welcome to Mining Co-Pilot!**\n\n'
              'I am your industrial AI assistant for mine operations, '
              'equipment health, and OEE analytics.\n\n'
              '* Query downtime telemetry logs\n'
              '* Inspect machine alerts (e.g. *IMA E06*, *IMA T19*)\n'
              '* Upload technical PDF manuals for RAG semantic search\n\n'
              '> ⚠️ **Backend offline** — responses are simulated until '
              'the FastAPI server is reachable at '
              '`${dotenv.env['API_BASE_URL'] ?? 'http://127.0.0.1:8000'}`.',
          timestamp: DateTime.now(),
        ));
    });
  }

  // ---------------------------------------------------------------------------
  // Session switching
  // ---------------------------------------------------------------------------

  Future<void> _switchToSession(String sessionId) async {
    setState(() {
      _currentSessionId = sessionId;
      _currentNamespace = null; // reset namespace on session switch
      _isLoadingHistory = true;
      _messages.clear();
    });
    try {
      final history = await _api.getSessionHistory(sessionId);
      setState(() {
        _messages.addAll(history.map(ChatMessageItem.fromApi));
      });
    } catch (e) {
      // Session history unavailable — start fresh in-session
    } finally {
      setState(() => _isLoadingHistory = false);
      _scrollToBottom();
    }
  }

  // ---------------------------------------------------------------------------
  // Action: New Chat
  // ---------------------------------------------------------------------------

  Future<void> _handleNewChat({bool closeDrawer = true}) async {
    if (closeDrawer && Navigator.canPop(context)) Navigator.of(context).pop();
    try {
      final session = await _api.createSession();
      final item = SessionItem.fromApi(session);
      setState(() {
        _sessions.insert(0, item);
        _currentSessionId = session.id;
        _messages
          ..clear()
          ..add(ChatMessageItem(
            id: 'welcome-${session.id}',
            role: 'assistant',
            content:
                'Started **New Chat Session**. Ask a question or upload a PDF document.',
            timestamp: DateTime.now(),
          ));
      });
    } catch (e) {
      // Backend offline — fake a local session so the UI remains usable
      final fakeId = 'local-${DateTime.now().millisecondsSinceEpoch}';
      setState(() {
        _currentSessionId = fakeId;
        _messages
          ..clear()
          ..add(ChatMessageItem(
            id: 'welcome-$fakeId',
            role: 'assistant',
            content: 'New session started (offline mode).',
            timestamp: DateTime.now(),
          ));
      });
    }
  }

  // ---------------------------------------------------------------------------
  // Action: Tap session in drawer
  // ---------------------------------------------------------------------------

  Future<void> _handleSelectSession(String sessionId) async {
    Navigator.of(context).pop();
    if (sessionId == _currentSessionId) return;
    await _switchToSession(sessionId);
  }

  // ---------------------------------------------------------------------------
  // Action: Send message with SSE streaming
  // ---------------------------------------------------------------------------

  Future<void> _handleSendMessage() async {
    final text = _inputController.text.trim();
    if (text.isEmpty || _isAiResponding || _currentSessionId == null) return;

    _inputController.clear();

    // 1. Append user bubble immediately
    setState(() {
      _messages.add(ChatMessageItem(
        id: 'user-${DateTime.now().millisecondsSinceEpoch}',
        role: 'user',
        content: text,
        timestamp: DateTime.now(),
      ));
      _isAiResponding = true;
    });
    _scrollToBottom();

    // 2. Create an empty AI bubble that streaming will fill in-place
    final aiMsgId = 'ai-${DateTime.now().millisecondsSinceEpoch}';
    final aiBubble = ChatMessageItem(
      id: aiMsgId,
      role: 'assistant',
      content: '',
      timestamp: DateTime.now(),
    );
    setState(() {
      _messages.add(aiBubble);
      _streamingBubbleIndex = _messages.length - 1;
    });

    try {
      await for (final token
          in _api.streamMessage(_currentSessionId!, text,
              namespace: _currentNamespace)) {
        if (!mounted) break;
        setState(() {
          _messages[_streamingBubbleIndex!].content += token;
        });
        _scrollToBottom();
      }
    } catch (_) {
      // Streaming failed — fall back to plain POST
      await _fallbackPost(text, _streamingBubbleIndex!);
    } finally {
      if (mounted) {
        setState(() {
          _isAiResponding = false;
          _streamingBubbleIndex = null;
        });
        _scrollToBottom();
      }
    }
  }

  /// Non-streaming fallback: plain POST to /session/{id}/message.
  /// Used when the SSE stream endpoint is unavailable.
  Future<void> _fallbackPost(String text, int bubbleIndex) async {
    try {
      final base =
          dotenv.env['API_BASE_URL'] ?? 'http://127.0.0.1:8000';
      final res = await http
          .post(
            Uri.parse('$base/session/$_currentSessionId/message'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'message': text}),
          )
          .timeout(const Duration(seconds: 10));
      if (res.statusCode == 200) {
        final data = jsonDecode(res.body) as Map<String, dynamic>;
        if (mounted) {
          setState(() {
            _messages[bubbleIndex].content =
                data['content'] as String? ?? '(empty)';
          });
        }
        return;
      }
    } catch (_) {}
    // Ultimate fallback: simulated offline response
    if (mounted) {
      setState(() {
        _messages[bubbleIndex].content =
            '### ⛏️ Co-Pilot Log Assessment\n\n'
            'Analysis of query: **"$text"**\n\n'
            '* **Equipment Target:** Monitored equipment fleet\n'
            '* **Telemetry Status:** Normal operating tolerances\n'
            '* **Downtime Impact:** `0.0 hrs`\n\n'
            '> 💡 *Backend offline. Phase 2B will connect LangChain + Pinecone.*';
      });
    }
  }

  // ---------------------------------------------------------------------------
  // Action: Pick and upload PDF via real multipart request
  // ---------------------------------------------------------------------------

  Future<void> _handlePickAndUploadPdf() async {
    try {
      final result = await FilePicker.platform.pickFiles(
        type: FileType.custom,
        allowedExtensions: ['pdf'],
        withData: true, // Required for Web + Android — loads bytes into memory
      );
      if (result == null || result.files.isEmpty) return;

      final picked = result.files.first;
      if (picked.bytes == null) {
        _showSnack('Could not read file bytes. Please try again.', error: true);
        return;
      }

      setState(() => _isUploadingPdf = true);

      final upload = await _api.uploadPdf(
        picked.name,
        picked.bytes!,
        sessionId: _currentSessionId, // bind namespace to current session
      );

      // Store namespace so follow-up stream requests search this PDF
      setState(() {
        _currentNamespace = upload.namespace;
        _messages.add(ChatMessageItem(
          id: 'upload-${DateTime.now().millisecondsSinceEpoch}',
          role: 'assistant',
          content:
              '📄 **Document Ingested Successfully**\n\n'
              '- **File:** `${upload.filename}`\n'
              '- **Size:** ${(upload.fileSizeBytes / 1024).toStringAsFixed(1)} KB\n'
              '- **Chunks embedded:** `${upload.chunkCount}`\n'
              '- **Vector Namespace:** `${upload.namespace}`\n'
              '- **Document ID:** `${upload.docId}`\n\n'
              '${upload.message}\n\n'
              'You can now ask questions against this document.',
          timestamp: DateTime.now(),
        ));
      });
      _scrollToBottom();
      _showSnack('Uploaded ${upload.filename}');
    } catch (e) {
      _showSnack('Upload failed: $e', error: true);
    } finally {
      setState(() => _isUploadingPdf = false);
    }
  }

  // ---------------------------------------------------------------------------
  // Helpers
  // ---------------------------------------------------------------------------

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 300),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _showSnack(String msg, {bool error = false}) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(
      backgroundColor:
          error ? Colors.redAccent : const Color(0xFF1E293B),
      content: Row(children: [
        Icon(
          error ? Icons.error_outline : Icons.check_circle,
          color: error ? Colors.white : const Color(0xFF38BDF8),
          size: 20,
        ),
        const SizedBox(width: 8),
        Expanded(child: Text(msg)),
      ]),
    ));
  }

  // ---------------------------------------------------------------------------
  // Build
  // ---------------------------------------------------------------------------

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Row(children: [
          Container(
            padding: const EdgeInsets.all(6),
            decoration: BoxDecoration(
              color: const Color(0xFF38BDF8).withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(8),
            ),
            child: const Icon(Icons.psychology_outlined,
                color: Color(0xFF38BDF8), size: 20),
          ),
          const SizedBox(width: 10),
          const Text('Mining Co-Pilot'),
        ]),
        actions: [
          IconButton(
            tooltip: 'Upload PDF Manual',
            icon: _isUploadingPdf
                ? const SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(
                        strokeWidth: 2, color: Color(0xFF38BDF8)))
                : const Icon(Icons.upload_file_outlined),
            onPressed: _isUploadingPdf ? null : _handlePickAndUploadPdf,
          ),
          const SizedBox(width: 8),
        ],
      ),
      drawer: _buildDrawer(),
      body: Column(children: [
        if (_isUploadingPdf || _isLoadingHistory)
          const LinearProgressIndicator(
            backgroundColor: Color(0xFF1E293B),
            valueColor:
                AlwaysStoppedAnimation<Color>(Color(0xFF38BDF8)),
          ),
        Expanded(
          child: _isLoadingHistory
              ? const Center(
                  child: CircularProgressIndicator(
                      color: Color(0xFF38BDF8)))
              : ListView.builder(
                  controller: _scrollController,
                  padding: const EdgeInsets.symmetric(
                      horizontal: 16, vertical: 16),
                  itemCount: _messages.length,
                  itemBuilder: (context, i) =>
                      _buildMessageBubble(_messages[i]),
                ),
        ),
        if (_isAiResponding) _buildTypingIndicator(),
        _buildInputBar(),
      ]),
    );
  }

  // ---------------------------------------------------------------------------
  // Drawer
  // ---------------------------------------------------------------------------

  Widget _buildDrawer() {
    return Drawer(
      backgroundColor: const Color(0xFF0F172A),
      child: SafeArea(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Padding(
              padding: const EdgeInsets.all(20),
              child: Row(children: [
                Container(
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(
                    color:
                        const Color(0xFF38BDF8).withValues(alpha: 0.2),
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: const Icon(Icons.precision_manufacturing,
                      color: Color(0xFF38BDF8), size: 24),
                ),
                const SizedBox(width: 12),
                const Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('Mining Co-Pilot',
                        style: TextStyle(
                            fontSize: 18,
                            fontWeight: FontWeight.bold,
                            color: Colors.white)),
                    Text('OEE & Operations AI',
                        style: TextStyle(
                            fontSize: 12, color: Colors.white54)),
                  ],
                ),
              ]),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: ElevatedButton.icon(
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF38BDF8),
                  foregroundColor: const Color(0xFF0F172A),
                  minimumSize: const Size.fromHeight(44),
                  shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(10)),
                ),
                icon: const Icon(Icons.add, size: 20),
                label: const Text('New chat',
                    style: TextStyle(fontWeight: FontWeight.bold)),
                onPressed: () => _handleNewChat(),
              ),
            ),
            const SizedBox(height: 16),
            const Padding(
              padding: EdgeInsets.symmetric(horizontal: 20, vertical: 4),
              child: Text('RECENT SESSIONS',
                  style: TextStyle(
                      fontSize: 11,
                      fontWeight: FontWeight.w600,
                      color: Colors.white38,
                      letterSpacing: 1.2)),
            ),
            Expanded(
              child: _isLoadingSessions
                  ? const Center(
                      child: CircularProgressIndicator(
                          color: Color(0xFF38BDF8)))
                  : ListView.separated(
                      itemCount: _sessions.length,
                      separatorBuilder: (_, __) => const Divider(
                          height: 1, color: Color(0xFF1E293B)),
                      itemBuilder: (context, i) {
                        final s = _sessions[i];
                        final selected = s.id == _currentSessionId;
                        return ListTile(
                          dense: true,
                          leading: Icon(Icons.chat_bubble_outline,
                              size: 18,
                              color: selected
                                  ? const Color(0xFF38BDF8)
                                  : Colors.white54),
                          title: Text(s.title,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                  color: selected
                                      ? Colors.white
                                      : Colors.white70,
                                  fontWeight: selected
                                      ? FontWeight.bold
                                      : FontWeight.normal)),
                          tileColor: selected
                              ? const Color(0xFF1E293B)
                              : Colors.transparent,
                          onTap: () => _handleSelectSession(s.id),
                        );
                      },
                    ),
            ),
            const Divider(color: Color(0xFF1E293B)),
            const Padding(
              padding: EdgeInsets.all(16),
              child: Row(children: [
                CircleAvatar(
                  radius: 16,
                  backgroundColor: Color(0xFF1E293B),
                  child: Icon(Icons.person,
                      color: Colors.white70, size: 18),
                ),
                SizedBox(width: 10),
                Expanded(
                  child: Text('Mining Engineer',
                      style: TextStyle(
                          fontSize: 13, color: Colors.white70)),
                ),
                Icon(Icons.settings_outlined,
                    color: Colors.white38, size: 18),
              ]),
            ),
          ],
        ),
      ),
    );
  }

  // ---------------------------------------------------------------------------
  // Message Bubbles — AI bubble supports progressive streaming via setState
  // ---------------------------------------------------------------------------

  Widget _buildMessageBubble(ChatMessageItem msg) {
    final isUser = msg.role == 'user';
    final isStreaming =
        _streamingBubbleIndex != null &&
        _messages.indexOf(msg) == _streamingBubbleIndex;

    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 8),
      child: Row(
        mainAxisAlignment:
            isUser ? MainAxisAlignment.end : MainAxisAlignment.start,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (!isUser) ...[
            Container(
              padding: const EdgeInsets.all(6),
              decoration: BoxDecoration(
                color: const Color(0xFF38BDF8).withValues(alpha: 0.15),
                shape: BoxShape.circle,
              ),
              child: const Icon(Icons.smart_toy_outlined,
                  color: Color(0xFF38BDF8), size: 18),
            ),
            const SizedBox(width: 10),
          ],
          Flexible(
            child: Container(
              padding: const EdgeInsets.symmetric(
                  horizontal: 16, vertical: 12),
              decoration: BoxDecoration(
                color: isUser
                    ? const Color(0xFF0284C7)
                    : const Color(0xFF1E293B),
                borderRadius: BorderRadius.only(
                  topLeft: const Radius.circular(16),
                  topRight: const Radius.circular(16),
                  bottomLeft: Radius.circular(isUser ? 16 : 4),
                  bottomRight: Radius.circular(isUser ? 4 : 16),
                ),
                border: Border.all(
                  color: isUser
                      ? Colors.transparent
                      : const Color(0xFF334155),
                  width: 1,
                ),
              ),
              child: isUser
                  ? Text(msg.content,
                      style: const TextStyle(
                          color: Colors.white,
                          fontSize: 14.5,
                          height: 1.4))
                  : msg.content.isEmpty && isStreaming
                      // Show a pulsing cursor while first token hasn't arrived
                      ? const SizedBox(
                          width: 16,
                          height: 16,
                          child: CircularProgressIndicator(
                              strokeWidth: 2,
                              color: Color(0xFF38BDF8)))
                      : MarkdownBody(
                          data: msg.content +
                              (isStreaming ? ' ▌' : ''), // streaming cursor
                          selectable: true,
                          styleSheet:
                              MarkdownStyleSheet.fromTheme(Theme.of(context))
                                  .copyWith(
                            p: const TextStyle(
                                color: Color(0xFFE2E8F0),
                                fontSize: 14.5,
                                height: 1.5),
                            code: const TextStyle(
                                backgroundColor: Color(0xFF0F172A),
                                color: Color(0xFF38BDF8),
                                fontFamily: 'monospace',
                                fontSize: 13),
                            codeblockDecoration: BoxDecoration(
                              color: const Color(0xFF0F172A),
                              borderRadius: BorderRadius.circular(8),
                              border: Border.all(
                                  color: const Color(0xFF334155)),
                            ),
                            blockquoteDecoration: BoxDecoration(
                              color: const Color(0xFF0F172A),
                              border: const Border(
                                left: BorderSide(
                                    color: Color(0xFF38BDF8), width: 3),
                              ),
                              borderRadius: BorderRadius.circular(4),
                            ),
                          ),
                        ),
            ),
          ),
          if (isUser) const SizedBox(width: 8),
        ],
      ),
    );
  }

  Widget _buildTypingIndicator() {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 8),
      child: Row(children: [
        const SizedBox(
          width: 14,
          height: 14,
          child: CircularProgressIndicator(
              strokeWidth: 2, color: Color(0xFF38BDF8)),
        ),
        const SizedBox(width: 10),
        Text('Mining Co-Pilot is analyzing logs...',
            style: TextStyle(
                fontSize: 12,
                color: Colors.white.withValues(alpha: 0.6),
                fontStyle: FontStyle.italic)),
      ]),
    );
  }

  // ---------------------------------------------------------------------------
  // Input Bar
  // ---------------------------------------------------------------------------

  Widget _buildInputBar() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: const BoxDecoration(
        color: Color(0xFF1E293B),
        border: Border(top: BorderSide(color: Color(0xFF334155), width: 1)),
      ),
      child: SafeArea(
        child: Row(children: [
          IconButton(
            tooltip: 'Attach PDF Document',
            icon: const Icon(Icons.attach_file, color: Color(0xFF38BDF8)),
            onPressed:
                _isUploadingPdf ? null : _handlePickAndUploadPdf,
          ),
          Expanded(
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 14),
              decoration: BoxDecoration(
                color: const Color(0xFF0F172A),
                borderRadius: BorderRadius.circular(24),
                border: Border.all(color: const Color(0xFF334155)),
              ),
              child: TextField(
                controller: _inputController,
                maxLines: 4,
                minLines: 1,
                style: const TextStyle(color: Colors.white, fontSize: 14),
                decoration: const InputDecoration(
                  hintText: 'Ask about equipment downtime, OEE, or logs...',
                  hintStyle:
                      TextStyle(color: Colors.white38, fontSize: 13.5),
                  border: InputBorder.none,
                  isDense: true,
                  contentPadding: EdgeInsets.symmetric(vertical: 10),
                ),
                onSubmitted: (_) => _handleSendMessage(),
              ),
            ),
          ),
          const SizedBox(width: 8),
          Container(
            decoration: const BoxDecoration(
                color: Color(0xFF38BDF8), shape: BoxShape.circle),
            child: IconButton(
              icon: const Icon(Icons.send_rounded,
                  color: Color(0xFF0F172A), size: 20),
              onPressed: _handleSendMessage,
            ),
          ),
        ]),
      ),
    );
  }
}
