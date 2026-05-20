import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:speech_to_text/speech_to_text.dart' as stt;

import 'phrase_mode.dart';

class ModeTextPage extends StatefulWidget {
  const ModeTextPage({super.key});

  @override
  State<ModeTextPage> createState() => _ModeTextPageState();
}

class _ModeTextPageState extends State<ModeTextPage> {
  final TextEditingController _controller = TextEditingController();
  final FocusNode _focusNode = FocusNode();
  final stt.SpeechToText _speech = stt.SpeechToText();

  final Map<String, List<String>> _wordImages = {};
  final List<String> _allWords = [];

  List<String> _suggestions = [];
  String _selectedWord = '';
  String? _selectedImagePath;
  String _status = 'Chargement du dataset...';

  bool _isLoading = true;
  bool _isListening = false;

  final Map<String, String> _voiceMap = {
    'مرحبا': 'mar7ba',
    'مرحبة': 'mar7ba',
    'أسلمة': '3aslema',
    'عسلمة': '3aslema',
    'شكرا': 'chokran',
    'شكراً': 'chokran',
    'bonjour': 'mar7ba',
    'merci': 'chokran',
    'non': 'non',
    'oui': 'oui',
    'لا': 'non',
    'نعم': 'oui',
    'تفضل': 'tfadhal',
    'من فضلك': 'men fadlek',
  };

  @override
  void initState() {
    super.initState();
    _controller.addListener(_updateSuggestions);
    _loadDatasetWords();
  }

  @override
  void dispose() {
    _controller.dispose();
    _focusNode.dispose();
    super.dispose();
  }

  Future<void> _loadDatasetWords() async {
    try {
      final assetManifest = await AssetManifest.loadFromAssetBundle(rootBundle);
      final allPaths = assetManifest.listAssets();

      _wordImages.clear();

      for (final path in allPaths) {
        final lower = path.toLowerCase();

        final isImage =
            lower.endsWith('.png') ||
            lower.endsWith('.jpg') ||
            lower.endsWith('.jpeg') ||
            lower.endsWith('.webp');

        if (!isImage) continue;
        if (!path.startsWith('assets/dataset/')) continue;

        final parts = path.split('/');
        if (parts.length < 5) continue;

        final word = parts[3].trim().toLowerCase();
        _wordImages.putIfAbsent(word, () => []);
        _wordImages[word]!.add(path);
      }

      _allWords
        ..clear()
        ..addAll(_wordImages.keys.toList()..sort());

      if (!mounted) return;
      setState(() {
        _isLoading = false;
        _status = '${_allWords.length} mots chargés depuis le dataset';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _isLoading = false;
        _status = 'Erreur chargement dataset: $e';
      });
    }
  }

  List<String> _getSuggestions(String query, {int maxResults = 6}) {
    final q = query.trim().toLowerCase();
    if (q.isEmpty) return [];

    final startsWith = _allWords.where((w) => w.startsWith(q));
    final contains = _allWords.where((w) => !w.startsWith(q) && w.contains(q));

    return [...startsWith, ...contains].take(maxResults).toList();
  }

  void _updateSuggestions() {
    final query = _controller.text;
    final nextSuggestions = _getSuggestions(query);

    if (!mounted) return;
    setState(() {
      _suggestions = nextSuggestions;
    });

    final exact = query.trim().toLowerCase();
    if (_wordImages.containsKey(exact) && exact != _selectedWord) {
      _selectWord(exact);
    }
  }

  Future<String?> _getBestImage(String word) async {
    final images = _wordImages[word];
    if (images == null || images.isEmpty) return null;

    String? bestPath;
    int bestScore = -1;

    for (final path in images) {
      try {
        final byteData = await rootBundle.load(path);
        final Uint8List bytes = byteData.buffer.asUint8List();

        final codec = await ui.instantiateImageCodec(bytes);
        final frame = await codec.getNextFrame();
        final img = frame.image;

        final score = img.width * img.height;
        if (score > bestScore) {
          bestScore = score;
          bestPath = path;
        }
      } catch (_) {
        continue;
      }
    }

    return bestPath ?? images.first;
  }

  Future<void> _selectWord(String word) async {
    _controller.value = TextEditingValue(
      text: word,
      selection: TextSelection.collapsed(offset: word.length),
    );

    if (!mounted) return;
    setState(() {
      _selectedWord = word;
      _selectedImagePath = null;
      _status = 'Analyse des images en cours...';
      _suggestions = _getSuggestions(word);
    });

    final bestImage = await _getBestImage(word);

    if (!mounted) return;
    setState(() {
      _selectedImagePath = bestImage;
      _status = bestImage != null
          ? 'Image trouvée pour "$word"'
          : 'Aucune image trouvée pour "$word"';
    });
  }

  String? _matchVoiceToWord(String transcript) {
    final t = transcript.trim().toLowerCase();

    if (_voiceMap.containsKey(t)) {
      final mapped = _voiceMap[t]!;
      if (_wordImages.containsKey(mapped)) return mapped;
    }

    if (_wordImages.containsKey(t)) return t;

    for (final entry in _voiceMap.entries) {
      if (t.contains(entry.key.toLowerCase())) {
        final mapped = entry.value.toLowerCase();
        if (_wordImages.containsKey(mapped)) return mapped;
      }
    }

    for (final word in _allWords) {
      if (t.contains(word)) return word;
    }

    final suggestions = _getSuggestions(t, maxResults: 1);
    return suggestions.isNotEmpty ? suggestions.first : null;
  }

  Future<void> _onMicPressed() async {
    if (_isListening) return;

    final available = await _speech.initialize();
    if (!available) {
      if (!mounted) return;
      setState(() {
        _status = 'Micro non disponible';
      });
      return;
    }

    if (!mounted) return;
    setState(() {
      _isListening = true;
      _status = 'Écoute en cours...';
    });

    await _speech.listen(
      localeId: 'fr_FR',
      listenFor: const Duration(seconds: 6),
      pauseFor: const Duration(seconds: 3),
      onResult: (result) async {
        if (!result.finalResult) return;

        final transcript = result.recognizedWords.trim();
        final matched = _matchVoiceToWord(transcript);

        if (matched != null) {
          if (mounted) {
            setState(() {
              _status = '"$transcript" → $matched';
            });
          }
          await _selectWord(matched);
        } else {
          if (!mounted) return;
          setState(() {
            _controller.text = transcript;
            _controller.selection = TextSelection.collapsed(
              offset: transcript.length,
            );
            _status = 'Aucun signe trouvé pour "$transcript"';
            _suggestions = _getSuggestions(transcript);
          });
        }
      },
    );

    await Future.delayed(const Duration(seconds: 7));
    await _speech.stop();

    if (!mounted) return;
    setState(() {
      _isListening = false;
    });
  }

  void _goToPhraseMode() {
    Navigator.push(
      context,
      MaterialPageRoute(builder: (_) => const PhraseModePage()),
    );
  }

  void _onSubmit() {
    final suggestions = _getSuggestions(_controller.text);
    if (suggestions.isNotEmpty) {
      _selectWord(suggestions.first);
    }
  }

  @override
  Widget build(BuildContext context) {
    const dark = Color(0xFF0D1117);
    const card = Color(0xFF161B22);
    const border = Color(0xFF30363D);
    const green = Color(0xFF00E5AA);
    const blue = Color(0xFF4FC3F7);
    const textDim = Color(0xFF8B949E);
    const white = Color(0xFFE6EDF3);

    return Scaffold(
      backgroundColor: dark,
      appBar: AppBar(
        backgroundColor: dark,
        elevation: 0,
        title: const Text(
          'TSL · Saisie Guidée',
          style: TextStyle(color: green, fontWeight: FontWeight.bold),
        ),
        iconTheme: const IconThemeData(color: white),
      ),
      body: _isLoading
          ? const Center(child: CircularProgressIndicator())
          : LayoutBuilder(
              builder: (context, constraints) {
                final isMobile = constraints.maxWidth < 850;

                final leftPanel = Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Tape ou dicte un mot',
                      style: TextStyle(color: textDim, fontSize: 16),
                    ),
                    const SizedBox(height: 16),
                    Row(
                      children: [
                        Expanded(
                          child: TextField(
                            controller: _controller,
                            focusNode: _focusNode,
                            onSubmitted: (_) => _onSubmit(),
                            style: const TextStyle(color: white),
                            decoration: InputDecoration(
                              hintText: 'Recherche...',
                              hintStyle: const TextStyle(color: textDim),
                              filled: true,
                              fillColor: const Color(0xFF0F141B),
                              contentPadding: const EdgeInsets.symmetric(
                                horizontal: 16,
                                vertical: 18,
                              ),
                              border: OutlineInputBorder(
                                borderRadius: BorderRadius.circular(16),
                                borderSide: const BorderSide(
                                  color: border,
                                  width: 1.2,
                                ),
                              ),
                              enabledBorder: OutlineInputBorder(
                                borderRadius: BorderRadius.circular(16),
                                borderSide: const BorderSide(
                                  color: border,
                                  width: 1.2,
                                ),
                              ),
                              focusedBorder: OutlineInputBorder(
                                borderRadius: BorderRadius.circular(16),
                                borderSide: const BorderSide(
                                  color: green,
                                  width: 1.5,
                                ),
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(width: 10),
                        InkWell(
                          onTap: _onMicPressed,
                          borderRadius: BorderRadius.circular(16),
                          child: Container(
                            padding: const EdgeInsets.all(16),
                            decoration: BoxDecoration(
                              color: _isListening
                                  ? blue
                                  : const Color(0xFF0F141B),
                              borderRadius: BorderRadius.circular(16),
                              border: Border.all(color: border),
                            ),
                            child: Icon(
                              _isListening ? Icons.mic : Icons.mic_none,
                              color: _isListening ? Colors.black : blue,
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    Text(
                      _status,
                      style: const TextStyle(color: textDim, fontSize: 15),
                    ),
                    const SizedBox(height: 16),
                    ElevatedButton.icon(
                      onPressed: _goToPhraseMode,
                      icon: const Icon(Icons.arrow_forward, color: dark),
                      label: const Text('Passer au mode phrase'),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: green,
                        foregroundColor: dark,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 18,
                          vertical: 14,
                        ),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(16),
                        ),
                      ),
                    ),
                    const SizedBox(height: 22),
                    const Text(
                      'Suggestions :',
                      style: TextStyle(
                        color: textDim,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 10),
                    Expanded(
                      child: _suggestions.isEmpty
                          ? const Center(
                              child: Text(
                                'Aucune suggestion',
                                style: TextStyle(color: textDim),
                              ),
                            )
                          : ListView.builder(
                              itemCount: _suggestions.length,
                              itemBuilder: (context, index) {
                                final word = _suggestions[index];
                                return Padding(
                                  padding: const EdgeInsets.only(bottom: 10),
                                  child: ElevatedButton(
                                    style: ElevatedButton.styleFrom(
                                      backgroundColor: card,
                                      foregroundColor: green,
                                      alignment: Alignment.centerLeft,
                                      side: const BorderSide(color: border),
                                      shape: RoundedRectangleBorder(
                                        borderRadius: BorderRadius.circular(14),
                                      ),
                                      padding: const EdgeInsets.symmetric(
                                        horizontal: 16,
                                        vertical: 16,
                                      ),
                                    ),
                                    onPressed: () => _selectWord(word),
                                    child: Text(
                                      word,
                                      style: const TextStyle(fontSize: 16),
                                    ),
                                  ),
                                );
                              },
                            ),
                    ),
                    const SizedBox(height: 10),
                    ElevatedButton.icon(
                      style: ElevatedButton.styleFrom(
                        backgroundColor: blue,
                        foregroundColor: Colors.black,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 18,
                          vertical: 14,
                        ),
                      ),
                      icon: const Icon(Icons.swap_horiz),
                      label: const Text('Passer au mode Phrase'),
                      onPressed: () {
                        Navigator.push(
                          context,
                          MaterialPageRoute(
                            builder: (_) => const PhraseModePage(),
                          ),
                        );
                      },
                    ),
                    const SizedBox(height: 18),
                    const Divider(color: border),
                    const SizedBox(height: 8),
                    const Text(
                      'Mot sélectionné :',
                      style: TextStyle(color: textDim),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      _selectedWord.isEmpty ? '-' : _selectedWord,
                      style: const TextStyle(
                        color: green,
                        fontSize: 28,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ],
                );

                final rightPanel = Container(
                  decoration: BoxDecoration(
                    color: card,
                    borderRadius: BorderRadius.circular(20),
                    border: Border.all(color: border),
                  ),
                  padding: const EdgeInsets.all(18),
                  child: Column(
                    children: [
                      const Align(
                        alignment: Alignment.centerLeft,
                        child: Text(
                          'Meilleure image du signe',
                          style: TextStyle(color: textDim, fontSize: 16),
                        ),
                      ),
                      const SizedBox(height: 18),
                      Expanded(
                        child: Center(
                          child: _selectedImagePath == null
                              ? const Text(
                                  '—',
                                  style: TextStyle(
                                    color: border,
                                    fontSize: 54,
                                    fontWeight: FontWeight.w300,
                                  ),
                                )
                              : ClipRRect(
                                  borderRadius: BorderRadius.circular(16),
                                  child: Image.asset(
                                    _selectedImagePath!,
                                    fit: BoxFit.contain,
                                  ),
                                ),
                        ),
                      ),
                      const SizedBox(height: 12),
                      Text(
                        _selectedImagePath == null
                            ? ''
                            : '$_selectedWord · ${_selectedImagePath!.split('/').last}',
                        style: const TextStyle(color: textDim),
                        textAlign: TextAlign.center,
                      ),
                    ],
                  ),
                );

                if (isMobile) {
                  return Padding(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      children: [
                        Expanded(flex: 5, child: leftPanel),
                        const SizedBox(height: 16),
                        Expanded(flex: 4, child: rightPanel),
                      ],
                    ),
                  );
                }

                return Padding(
                  padding: const EdgeInsets.all(20),
                  child: Row(
                    children: [
                      Expanded(flex: 5, child: leftPanel),
                      const SizedBox(width: 20),
                      Expanded(flex: 5, child: rightPanel),
                    ],
                  ),
                );
              },
            ),
    );
  }
}
