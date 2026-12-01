import 'dart:typed_data';

import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/providers.dart';
import 'document.dart';

class DocumentsController extends AsyncNotifier<List<DocumentInfo>> {
  @override
  Future<List<DocumentInfo>> build() => ref.watch(apiProvider).listDocuments();

  Future<void> refresh() async {
    state = await AsyncValue.guard(() => ref.read(apiProvider).listDocuments());
  }

  Future<DocumentInfo> uploadFile(String filename, Uint8List bytes) async {
    final doc = await ref
        .read(apiProvider)
        .uploadFile(filename: filename, bytes: bytes);
    await refresh();
    return doc;
  }

  Future<DocumentInfo> uploadText(
    String title,
    String text,
    String? language,
  ) async {
    final doc = await ref
        .read(apiProvider)
        .uploadText(title: title, text: text, language: language);
    await refresh();
    return doc;
  }

  Future<void> delete(String id) async {
    await ref.read(apiProvider).deleteDocument(id);
    ref.read(selectedDocsProvider.notifier).remove(id);
    await refresh();
  }
}

final documentsProvider =
    AsyncNotifierProvider<DocumentsController, List<DocumentInfo>>(
      DocumentsController.new,
    );

/// Documents the user has scoped the chat to (empty = search everything).
class SelectedDocs extends Notifier<Set<String>> {
  @override
  Set<String> build() => {};

  void toggle(String id) =>
      state = state.contains(id) ? ({...state}..remove(id)) : {...state, id};
  void remove(String id) => state = {...state}..remove(id);
  void clear() => state = {};
}

final selectedDocsProvider = NotifierProvider<SelectedDocs, Set<String>>(
  SelectedDocs.new,
);
