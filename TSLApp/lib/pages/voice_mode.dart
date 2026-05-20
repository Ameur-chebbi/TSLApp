import 'package:flutter/material.dart';

class PhraseModePage extends StatelessWidget {
  const PhraseModePage({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("Mode Phrase")),
      body: const Center(
        child: Text("Page Mode Phrase", style: TextStyle(fontSize: 20)),
      ),
    );
  }
}
