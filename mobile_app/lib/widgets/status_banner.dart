import 'package:flutter/material.dart';
import 'package:mobile_app/models/detection_state.dart';

class StatusBanner extends StatelessWidget {
  final AccessStatus status;
  final String? warningMessage;

  const StatusBanner({
    super.key,
    required this.status,
    this.warningMessage,
  });

  @override
  Widget build(BuildContext context) {
    final (Color bg, IconData icon, String title, String subtitle) =
        switch (status) {
      AccessStatus.waiting => (
          const Color(0xFF475569),
          Icons.face_retouching_natural,
          'MENUNGGU WAJAH',
          'Arahkan kamera ke wajah atau pilih foto galeri',
        ),
      AccessStatus.granted => (
          const Color(0xFF15803D),
          Icons.verified_user_rounded,
          'AKSES DITERIMA (R13+)',
          'Semua wajah memenuhi kategori 13 tahun ke atas',
        ),
      AccessStatus.denied => (
          const Color(0xFFB91C1C),
          Icons.warning_amber_rounded,
          'AKSES DITOLAK / WAJIB PENDAMPING',
          'Terdeteksi penonton di bawah 13 tahun',
        ),
    };

    return AnimatedContainer(
      duration: const Duration(milliseconds: 200),
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      decoration: BoxDecoration(
        color: bg,
        boxShadow: const [
          BoxShadow(
            color: Colors.black26,
            blurRadius: 6,
            offset: Offset(0, 2),
          ),
        ],
      ),
      child: SafeArea(
        bottom: false,
        child: Row(
          children: [
            Icon(icon, color: Colors.white, size: 30),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    title,
                    style: const TextStyle(
                      color: Colors.white,
                      fontWeight: FontWeight.w800,
                      fontSize: 15,
                      letterSpacing: 0.4,
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    warningMessage ?? subtitle,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: Colors.white.withValues(alpha: 0.9),
                      fontSize: 12,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
