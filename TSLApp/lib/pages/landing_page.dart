import 'package:flutter/material.dart';
import 'text_mode.dart';
import 'dart:math' as math;

// ─────────────────────────────────────────────
// Entry point
// ─────────────────────────────────────────────
void main() {
  runApp(const TSLApp());
}

class TSLApp extends StatelessWidget {
  const TSLApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'TSL - Sign Language App',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF0D1117),
        fontFamily: 'Roboto',
      ),
      home: const LandingPage(),
    );
  }
}

// ─────────────────────────────────────────────
// Palette
// ─────────────────────────────────────────────
class AppColors {
  static const bg = Color(0xFF0D1117);
  static const bgCard = Color(0xFF161B22);
  static const bgCardHov = Color(0xFF1C2128);
  static const blue = Color(0xFF4FC3F7); // logo blue
  static const blueDeep = Color(0xFF1565C0);
  static const blueLight = Color(0xFF81D4FA);
  static const green = Color(0xFF00E5AA);
  static const purple = Color(0xFFB39DDB);
  static const orange = Color(0xFFFFB74D);
  static const border = Color(0xFF30363D);
  static const textDim = Color(0xFF6E7681);
  static const textMid = Color(0xFF8B949E);
  static const textLight = Color(0xFFCDD9E5);
  static const white = Color(0xFFE6EDF3);
}

// ─────────────────────────────────────────────
// Home Screen
// ─────────────────────────────────────────────
class LandingPage extends StatefulWidget {
  const LandingPage({super.key});

  @override
  State<LandingPage> createState() => _LandingPageState();
}

class _LandingPageState extends State<LandingPage>
    with TickerProviderStateMixin {
  late final AnimationController _fadeCtrl;
  late final AnimationController _pulseCtrl;
  late final AnimationController _floatCtrl;

  late final Animation<double> _fadeAnim;
  late final Animation<double> _pulseAnim;
  late final Animation<double> _floatAnim;

  final List<_CardData> _cards = const [
    _CardData(
      icon: Icons.keyboard_alt_outlined,
      label: 'Mode Texte',
      subtitle: 'Saisie guidée par suggestions',
      color: AppColors.green,
      gradientEnd: Color(0xFF00BFA5),
      delay: 0,
    ),
    _CardData(
      icon: Icons.mic_none_rounded,
      label: 'Mode Voix',
      subtitle: 'Dictée vocale intelligente',
      color: AppColors.blue,
      gradientEnd: Color(0xFF0288D1),
      delay: 120,
    ),
    _CardData(
      icon: Icons.videocam_outlined,
      label: 'Mode Caméra',
      subtitle: 'Détection en temps réel',
      color: AppColors.orange,
      gradientEnd: Color(0xFFE65100),
      delay: 240,
    ),
  ];

  @override
  void initState() {
    super.initState();

    _fadeCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 900),
    );
    _pulseCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 2800),
    )..repeat(reverse: true);
    _floatCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 3600),
    )..repeat(reverse: true);

    _fadeAnim = CurvedAnimation(parent: _fadeCtrl, curve: Curves.easeOut);
    _pulseAnim = CurvedAnimation(parent: _pulseCtrl, curve: Curves.easeInOut);
    _floatAnim = CurvedAnimation(parent: _floatCtrl, curve: Curves.easeInOut);

    _fadeCtrl.forward();
  }

  @override
  void dispose() {
    _fadeCtrl.dispose();
    _pulseCtrl.dispose();
    _floatCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final size = MediaQuery.of(context).size;

    return Scaffold(
      backgroundColor: AppColors.bg,
      body: Stack(
        children: [
          // ── Background glow blobs ──
          _BackgroundBlobs(pulseAnim: _pulseAnim),

          // ── Main content ──
          SafeArea(
            child: FadeTransition(
              opacity: _fadeAnim,
              child: SingleChildScrollView(
                physics: const BouncingScrollPhysics(),
                child: ConstrainedBox(
                  constraints: BoxConstraints(
                    minHeight: math.max(0, size.height - 40),
                  ),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 24),
                    child: Column(
                      children: [
                        const SizedBox(height: 48),

                        // ── Logo + titre ──
                        _LogoSection(floatAnim: _floatAnim),

                        const SizedBox(height: 52),

                        // ── Subtitle ──
                        Text(
                          'Choisissez un mode d\'interaction',
                          style: TextStyle(
                            color: AppColors.textMid,
                            fontSize: 13,
                            letterSpacing: 1.2,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                        const SizedBox(height: 24),

                        // ── Mode cards ──
                        ..._cards.asMap().entries.map((e) {
                          return _AnimatedCard(
                            data: e.value,
                            index: e.key,
                            fadeCtrl: _fadeCtrl,
                            onTap: () => _onCardTap(context, e.value.label),
                          );
                        }),

                        const SizedBox(height: 40),

                        // ── Footer ──
                        Text(
                          'Tunisian Sign Language · AI Recognition',
                          style: TextStyle(
                            color: AppColors.textDim,
                            fontSize: 11,
                            letterSpacing: 0.8,
                          ),
                        ),
                        const SizedBox(height: 24),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  void _onCardTap(BuildContext context, String mode) {
    if (mode == 'Mode Texte') {
      Navigator.push(
        context,
        MaterialPageRoute(builder: (_) => const ModeTextPage()),
      );
      return;
    }

    ScaffoldMessenger.of(
      context,
    ).showSnackBar(SnackBar(content: Text('Ouverture : $mode')));
  }
}

// ─────────────────────────────────────────────
// Logo + Titre
// ─────────────────────────────────────────────
class _LogoSection extends StatelessWidget {
  final Animation<double> floatAnim;
  const _LogoSection({required this.floatAnim});

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: floatAnim,
      builder: (_, child) {
        final offsetY = -6.0 + floatAnim.value * 12.0;
        return Transform.translate(offset: Offset(0, offsetY), child: child);
      },
      child: Column(
        children: [
          // ── Logo ring ──
          Container(
            width: 148,
            height: 148,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              gradient: const RadialGradient(
                colors: [Color(0xFF1E6FA8), Color(0xFF0D3D6B)],
                center: Alignment(-0.3, -0.3),
              ),
              boxShadow: [
                BoxShadow(
                  color: AppColors.blue.withOpacity(0.35),
                  blurRadius: 40,
                  spreadRadius: 4,
                ),
                BoxShadow(
                  color: AppColors.blue.withOpacity(0.15),
                  blurRadius: 80,
                  spreadRadius: 12,
                ),
              ],
              border: Border.all(
                color: AppColors.blue.withOpacity(0.4),
                width: 1.5,
              ),
            ),
            child: Padding(
              padding: const EdgeInsets.all(22),
              child: _LogoIconCombo(),
            ),
          ),

          const SizedBox(height: 28),

          // ── App name ──
          ShaderMask(
            shaderCallback: (bounds) => const LinearGradient(
              colors: [AppColors.blueLight, AppColors.blue],
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
            ).createShader(bounds),
            child: const Text(
              'TSL',
              style: TextStyle(
                fontSize: 44,
                fontWeight: FontWeight.w900,
                color: Colors.white,
                letterSpacing: 6,
                height: 1,
              ),
            ),
          ),

          const SizedBox(height: 6),

          Text(
            'Sign Language App',
            style: TextStyle(
              fontSize: 15,
              color: AppColors.blue.withOpacity(0.85),
              fontWeight: FontWeight.w500,
              letterSpacing: 2.5,
            ),
          ),
        ],
      ),
    );
  }
}

// ─────────────────────────────────────────────
// Custom logo icon (micro + main + caméra)
// reproduit le style du logo fourni
// ─────────────────────────────────────────────
class _LogoIconCombo extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return Stack(
      alignment: Alignment.center,
      children: [
        // Main / signe
        Positioned(
          right: 2,
          top: 0,
          child: Icon(
            Icons.sign_language_outlined,
            color: AppColors.bgCard.withOpacity(0.9),
            size: 56,
          ),
        ),
        // Micro
        Positioned(
          left: 0,
          bottom: 4,
          child: Icon(
            Icons.mic_rounded,
            color: AppColors.bgCard.withOpacity(0.9),
            size: 42,
          ),
        ),
        // Caméra
        Positioned(
          right: 0,
          bottom: 0,
          child: Icon(
            Icons.camera_alt_rounded,
            color: AppColors.bgCard.withOpacity(0.9),
            size: 30,
          ),
        ),
      ],
    );
  }
}

// ─────────────────────────────────────────────
// Mode Card data
// ─────────────────────────────────────────────
class _CardData {
  final IconData icon;
  final String label;
  final String subtitle;
  final Color color;
  final Color gradientEnd;
  final int delay; // ms

  const _CardData({
    required this.icon,
    required this.label,
    required this.subtitle,
    required this.color,
    required this.gradientEnd,
    required this.delay,
  });
}

// ─────────────────────────────────────────────
// Animated Mode Card
// ─────────────────────────────────────────────
class _AnimatedCard extends StatefulWidget {
  final _CardData data;
  final int index;
  final AnimationController fadeCtrl;
  final VoidCallback onTap;

  const _AnimatedCard({
    required this.data,
    required this.index,
    required this.fadeCtrl,
    required this.onTap,
  });

  @override
  State<_AnimatedCard> createState() => _AnimatedCardState();
}

class _AnimatedCardState extends State<_AnimatedCard>
    with SingleTickerProviderStateMixin {
  late final AnimationController _hoverCtrl;
  late final Animation<double> _scaleAnim;
  late final Animation<double> _glowAnim;

  bool _pressed = false;

  @override
  void initState() {
    super.initState();
    _hoverCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 180),
    );
    _scaleAnim = Tween<double>(
      begin: 1.0,
      end: 0.97,
    ).animate(CurvedAnimation(parent: _hoverCtrl, curve: Curves.easeOut));
    _glowAnim = Tween<double>(
      begin: 0.0,
      end: 1.0,
    ).animate(CurvedAnimation(parent: _hoverCtrl, curve: Curves.easeOut));
  }

  @override
  void dispose() {
    _hoverCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 14),
      child: AnimatedBuilder(
        animation: _scaleAnim,
        builder: (_, child) =>
            Transform.scale(scale: _scaleAnim.value, child: child),
        child: GestureDetector(
          onTapDown: (_) {
            _hoverCtrl.forward();
            setState(() => _pressed = true);
          },
          onTapUp: (_) {
            _hoverCtrl.reverse();
            setState(() => _pressed = false);
            widget.onTap();
          },
          onTapCancel: () {
            _hoverCtrl.reverse();
            setState(() => _pressed = false);
          },
          child: AnimatedBuilder(
            animation: _glowAnim,
            builder: (_, __) => Container(
              height: 82,
              decoration: BoxDecoration(
                color: AppColors.bgCard,
                borderRadius: BorderRadius.circular(20),
                border: Border.all(
                  color: Color.lerp(
                    AppColors.border,
                    widget.data.color.withOpacity(0.7),
                    _glowAnim.value,
                  )!,
                  width: 1.5,
                ),
                boxShadow: [
                  BoxShadow(
                    color: widget.data.color.withOpacity(
                      0.12 * _glowAnim.value,
                    ),
                    blurRadius: 20,
                    spreadRadius: 2,
                  ),
                ],
              ),
              child: Row(
                children: [
                  const SizedBox(width: 20),

                  // Icon container
                  Container(
                    width: 50,
                    height: 50,
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(14),
                      gradient: LinearGradient(
                        colors: [
                          widget.data.color.withOpacity(0.18),
                          widget.data.gradientEnd.withOpacity(0.08),
                        ],
                        begin: Alignment.topLeft,
                        end: Alignment.bottomRight,
                      ),
                      border: Border.all(
                        color: widget.data.color.withOpacity(0.25),
                        width: 1,
                      ),
                    ),
                    child: Icon(
                      widget.data.icon,
                      color: widget.data.color,
                      size: 26,
                    ),
                  ),

                  const SizedBox(width: 18),

                  // Text
                  Expanded(
                    child: Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          widget.data.label,
                          style: const TextStyle(
                            color: AppColors.white,
                            fontSize: 16,
                            fontWeight: FontWeight.w700,
                            letterSpacing: 0.2,
                          ),
                        ),
                        const SizedBox(height: 3),
                        Text(
                          widget.data.subtitle,
                          style: const TextStyle(
                            color: AppColors.textMid,
                            fontSize: 12,
                            fontWeight: FontWeight.w400,
                          ),
                        ),
                      ],
                    ),
                  ),

                  // Arrow
                  Padding(
                    padding: const EdgeInsets.only(right: 20),
                    child: Icon(
                      Icons.arrow_forward_ios_rounded,
                      color: widget.data.color.withOpacity(0.6),
                      size: 16,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

// ─────────────────────────────────────────────
// Background ambient blobs
// ─────────────────────────────────────────────
class _BackgroundBlobs extends StatelessWidget {
  final Animation<double> pulseAnim;
  const _BackgroundBlobs({required this.pulseAnim});

  @override
  Widget build(BuildContext context) {
    final size = MediaQuery.of(context).size;
    return AnimatedBuilder(
      animation: pulseAnim,
      builder: (_, __) =>
          CustomPaint(size: size, painter: _BlobPainter(pulseAnim.value)),
    );
  }
}

class _BlobPainter extends CustomPainter {
  final double t;
  _BlobPainter(this.t);

  @override
  void paint(Canvas canvas, Size size) {
    // Blob 1 — bleu haut gauche
    final p1 = Paint()
      ..shader =
          RadialGradient(
            colors: [
              const Color(0xFF1565C0).withOpacity(0.18 + t * 0.06),
              Colors.transparent,
            ],
          ).createShader(
            Rect.fromCircle(
              center: Offset(size.width * 0.15, size.height * 0.12),
              radius: 200,
            ),
          );
    canvas.drawCircle(
      Offset(size.width * 0.15, size.height * 0.12),
      180 + t * 20,
      p1,
    );

    // Blob 2 — vert bas droite
    final p2 = Paint()
      ..shader =
          RadialGradient(
            colors: [
              const Color(0xFF00695C).withOpacity(0.13 + t * 0.05),
              Colors.transparent,
            ],
          ).createShader(
            Rect.fromCircle(
              center: Offset(size.width * 0.85, size.height * 0.75),
              radius: 180,
            ),
          );
    canvas.drawCircle(
      Offset(size.width * 0.85, size.height * 0.75),
      160 + t * 18,
      p2,
    );

    // Blob 3 — subtil centre
    final p3 = Paint()
      ..shader =
          RadialGradient(
            colors: [
              const Color(0xFF0D47A1).withOpacity(0.08),
              Colors.transparent,
            ],
          ).createShader(
            Rect.fromCircle(
              center: Offset(size.width * 0.5, size.height * 0.45),
              radius: 260,
            ),
          );
    canvas.drawCircle(
      Offset(size.width * 0.5, size.height * 0.45),
      240 + t * 15,
      p3,
    );
  }

  @override
  bool shouldRepaint(_BlobPainter old) => old.t != t;
}
