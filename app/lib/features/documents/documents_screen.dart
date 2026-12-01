import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:image_picker/image_picker.dart';

import '../../core/providers.dart';
import 'document.dart';
import 'documents_controller.dart';

class DocumentsScreen extends ConsumerStatefulWidget {
  const DocumentsScreen({super.key});

  @override
  ConsumerState<DocumentsScreen> createState() => _DocumentsScreenState();
}

class _DocumentsScreenState extends ConsumerState<DocumentsScreen> {
  bool _busy = false;
  String _busyLabel = '';

  void _snack(String msg) =>
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg)));

  Future<void> _run(String label, Future<void> Function() task) async {
    setState(() {
      _busy = true;
      _busyLabel = label;
    });
    try {
      await task();
    } catch (e) {
      _snack('$e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _pickFile() async {
    final files = await FilePicker.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['pdf', 'docx', 'txt', 'md'],
    );
    if (files.isEmpty) return;
    final file = files.first;
    await _run('Chunking & embedding ${file.name}…', () async {
      final doc = await ref
          .read(documentsProvider.notifier)
          .uploadFile(file.name, await file.readAsBytes());
      _snack('Indexed ${doc.filename}: ${doc.chunks} chunks');
    });
  }

  Future<void> _scan(ImageSource source) async {
    final image = await ImagePicker().pickImage(
      source: source,
      imageQuality: 90,
    );
    if (image == null) return;
    setState(() {
      _busy = true;
      _busyLabel = 'Recognising text on device (ML Kit)…';
    });
    try {
      final ocr = await ref.read(ocrServiceProvider).recognise(image.path);
      if (!mounted) return;
      setState(() => _busy = false);
      if (ocr.text.trim().isEmpty) {
        _snack('No text found in that image');
        return;
      }
      final reviewed = await showModalBottomSheet<(String, String)>(
        context: context,
        isScrollControlled: true,
        builder: (_) => _OcrReviewSheet(text: ocr.text, language: ocr.language),
      );
      if (reviewed == null) return;
      await _run('Indexing scanned text…', () async {
        final doc = await ref
            .read(documentsProvider.notifier)
            .uploadText(reviewed.$1, reviewed.$2, ocr.language);
        _snack('Indexed ${doc.filename}: ${doc.chunks} chunks');
      });
    } catch (e) {
      if (mounted) setState(() => _busy = false);
      _snack('$e');
    }
  }

  void _showAddSheet() {
    showModalBottomSheet<void>(
      context: context,
      builder: (ctx) => SafeArea(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            ListTile(
              leading: const Icon(Icons.upload_file),
              title: const Text('Upload file'),
              subtitle: const Text('PDF, DOCX, TXT, Markdown'),
              onTap: () {
                Navigator.pop(ctx);
                _pickFile();
              },
            ),
            ListTile(
              leading: const Icon(Icons.document_scanner_outlined),
              title: const Text('Scan with camera'),
              subtitle: const Text('On-device OCR with Google ML Kit'),
              onTap: () {
                Navigator.pop(ctx);
                _scan(ImageSource.camera);
              },
            ),
            ListTile(
              leading: const Icon(Icons.image_outlined),
              title: const Text('Text from photo'),
              onTap: () {
                Navigator.pop(ctx);
                _scan(ImageSource.gallery);
              },
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final docs = ref.watch(documentsProvider);
    final selected = ref.watch(selectedDocsProvider);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Documents'),
        actions: [
          if (selected.isNotEmpty)
            TextButton(
              onPressed: ref.read(selectedDocsProvider.notifier).clear,
              child: Text('Clear (${selected.length})'),
            ),
        ],
        bottom: _busy
            ? PreferredSize(
                preferredSize: const Size.fromHeight(40),
                child: Column(
                  children: [
                    Text(
                      _busyLabel,
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                    const SizedBox(height: 6),
                    const LinearProgressIndicator(),
                  ],
                ),
              )
            : null,
      ),
      floatingActionButton: FloatingActionButton.extended(
        onPressed: _busy ? null : _showAddSheet,
        icon: const Icon(Icons.add),
        label: const Text('Add'),
      ),
      body: RefreshIndicator(
        onRefresh: ref.read(documentsProvider.notifier).refresh,
        child: docs.when(
          loading: () => const Center(child: CircularProgressIndicator()),
          error: (e, _) => _Message(
            icon: Icons.cloud_off,
            title: 'Backend not reachable',
            body:
                '$e\n\nStart the API (see README) or change the URL in Settings.',
          ),
          data: (list) => list.isEmpty
              ? const _Message(
                  icon: Icons.folder_open,
                  title: 'No documents yet',
                  body: 'Upload a file or scan a page. DocMind chunks it, embeds it and lets you ask questions with cited answers.',
                )
              : ListView.separated(
                  padding: const EdgeInsets.only(bottom: 96),
                  itemCount: list.length + 1,
                  separatorBuilder: (_, _) => const Divider(height: 1),
                  itemBuilder: (_, i) => i == 0
                      ? Padding(
                          padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
                          child: Text(
                            selected.isEmpty
                                ? 'Questions search all documents. Tick documents to limit the search.'
                                : 'Questions search ${selected.length} selected document(s).',
                            style: Theme.of(context).textTheme.bodySmall,
                          ),
                        )
                      : _DocumentTile(
                          doc: list[i - 1],
                          selected: selected.contains(list[i - 1].id),
                        ),
                ),
        ),
      ),
    );
  }
}

class _DocumentTile extends ConsumerWidget {
  const _DocumentTile({required this.doc, required this.selected});
  final DocumentInfo doc;
  final bool selected;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final meta = [
      if (doc.pages > 1) '${doc.pages} pages',
      '${doc.chunks} chunks',
      '${(doc.sizeBytes / 1024).toStringAsFixed(doc.sizeBytes < 10240 ? 1 : 0)} KB',
      if (doc.language != null) doc.language!.toUpperCase(),
    ].join(' · ');
    return Dismissible(
      key: ValueKey(doc.id),
      direction: DismissDirection.endToStart,
      background: Container(
        color: Theme.of(context).colorScheme.errorContainer,
        alignment: Alignment.centerRight,
        padding: const EdgeInsets.only(right: 24),
        child: const Icon(Icons.delete_outline),
      ),
      confirmDismiss: (_) => showDialog<bool>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: const Text('Delete document?'),
          content: Text(
            '${doc.filename} and its ${doc.chunks} embedded chunks will be removed.',
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx, false),
              child: const Text('Cancel'),
            ),
            FilledButton(
              onPressed: () => Navigator.pop(ctx, true),
              child: const Text('Delete'),
            ),
          ],
        ),
      ),
      onDismissed: (_) => ref.read(documentsProvider.notifier).delete(doc.id),
      child: CheckboxListTile(
        value: selected,
        onChanged: (_) =>
            ref.read(selectedDocsProvider.notifier).toggle(doc.id),
        secondary: Icon(
          doc.source == 'ocr'
              ? Icons.document_scanner_outlined
              : _iconFor(doc.filename),
        ),
        title: Text(doc.filename, maxLines: 1, overflow: TextOverflow.ellipsis),
        subtitle: Text(meta),
      ),
    );
  }

  IconData _iconFor(String name) {
    final n = name.toLowerCase();
    if (n.endsWith('.pdf')) return Icons.picture_as_pdf_outlined;
    if (n.endsWith('.docx')) return Icons.description_outlined;
    return Icons.notes;
  }
}

class _OcrReviewSheet extends StatefulWidget {
  const _OcrReviewSheet({required this.text, this.language});
  final String text;
  final String? language;

  @override
  State<_OcrReviewSheet> createState() => _OcrReviewSheetState();
}

class _OcrReviewSheetState extends State<_OcrReviewSheet> {
  late final _title = TextEditingController(
    text: 'Scan ${DateTime.now().toString().substring(0, 16)}',
  );
  late final _text = TextEditingController(text: widget.text);

  @override
  void dispose() {
    _title.dispose();
    _text.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: EdgeInsets.fromLTRB(
        16,
        16,
        16,
        MediaQuery.viewInsetsOf(context).bottom + 16,
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Text(
                'Review recognised text',
                style: Theme.of(context).textTheme.titleMedium,
              ),
              const Spacer(),
              if (widget.language != null)
                Chip(
                  label: Text('Language: ${widget.language!.toUpperCase()}'),
                ),
            ],
          ),
          const SizedBox(height: 12),
          TextField(
            controller: _title,
            decoration: const InputDecoration(
              labelText: 'Title',
              border: OutlineInputBorder(),
            ),
          ),
          const SizedBox(height: 12),
          SizedBox(
            height: MediaQuery.sizeOf(context).height * 0.4,
            child: TextField(
              controller: _text,
              maxLines: null,
              expands: true,
              decoration: const InputDecoration(border: OutlineInputBorder()),
            ),
          ),
          const SizedBox(height: 12),
          SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              icon: const Icon(Icons.check),
              label: const Text('Index this text'),
              onPressed: () => Navigator.pop(context, (
                _title.text.trim(),
                _text.text.trim(),
              )),
            ),
          ),
        ],
      ),
    );
  }
}

class _Message extends StatelessWidget {
  const _Message({required this.icon, required this.title, required this.body});
  final IconData icon;
  final String title;
  final String body;

  @override
  Widget build(BuildContext context) => ListView(
    padding: const EdgeInsets.all(32),
    children: [
      const SizedBox(height: 80),
      Icon(icon, size: 56, color: Theme.of(context).colorScheme.outline),
      const SizedBox(height: 16),
      Text(
        title,
        textAlign: TextAlign.center,
        style: Theme.of(context).textTheme.titleMedium,
      ),
      const SizedBox(height: 8),
      Text(body, textAlign: TextAlign.center),
    ],
  );
}
