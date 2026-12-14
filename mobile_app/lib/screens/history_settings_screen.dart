import 'package:flutter/material.dart';
import 'package:mobile_app/models/detection_state.dart';

class HistorySettingsScreen extends StatelessWidget {
  final AppState appState;

  const HistorySettingsScreen({super.key, required this.appState});

  String _formatTime(DateTime dt) {
    final h = dt.hour.toString().padLeft(2, '0');
    final m = dt.minute.toString().padLeft(2, '0');
    final s = dt.second.toString().padLeft(2, '0');
    final d = dt.day.toString().padLeft(2, '0');
    final mo = dt.month.toString().padLeft(2, '0');
    return '$d/$mo ${dt.year} $h:$m:$s';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Pengaturan & Log Pengujian'),
      ),
      body: ListenableBuilder(
        listenable: appState,
        builder: (context, _) {
          final logs = appState.logs;
          return ListView(
            padding: const EdgeInsets.all(16),
            children: [
              // Bagian 1: Kalibrasi Model
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Text(
                            'Kalibrasi Model YOLO (Rust)',
                            style: Theme.of(context)
                                .textTheme
                                .titleMedium
                                ?.copyWith(fontWeight: FontWeight.w700),
                          ),
                          TextButton.icon(
                            onPressed: appState.resetThresholds,
                            icon: const Icon(Icons.restart_alt, size: 18),
                            label: const Text('Reset'),
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          const Text('Confidence Threshold'),
                          Text(
                            appState.confThreshold.toStringAsFixed(2),
                            style: const TextStyle(
                              fontWeight: FontWeight.bold,
                              fontFeatures: [FontFeature.tabularFigures()],
                            ),
                          ),
                        ],
                      ),
                      Slider(
                        value: appState.confThreshold,
                        min: 0.25,
                        max: 0.90,
                        divisions: 65,
                        label: appState.confThreshold.toStringAsFixed(2),
                        onChanged: appState.setConfThreshold,
                      ),
                      const SizedBox(height: 4),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          const Text('IoU Threshold / NMS'),
                          Text(
                            appState.iouThreshold.toStringAsFixed(2),
                            style: const TextStyle(
                              fontWeight: FontWeight.bold,
                              fontFeatures: [FontFeature.tabularFigures()],
                            ),
                          ),
                        ],
                      ),
                      Slider(
                        value: appState.iouThreshold,
                        min: 0.20,
                        max: 0.70,
                        divisions: 50,
                        label: appState.iouThreshold.toStringAsFixed(2),
                        onChanged: appState.setIouThreshold,
                      ),
                      Text(
                        'Default: Confidence 0.50 | IoU/NMS 0.45. Turunkan Confidence di kondisi cahaya redup; naikkan untuk mengurangi false positive.',
                        style: Theme.of(context).textTheme.bodySmall,
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 16),

              // Bagian 2: Log Riwayat Deteksi
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(
                    'Log Riwayat Deteksi (${logs.length})',
                    style: Theme.of(context)
                        .textTheme
                        .titleMedium
                        ?.copyWith(fontWeight: FontWeight.w700),
                  ),
                  TextButton.icon(
                    onPressed: logs.isEmpty ? null : appState.clearLogs,
                    icon: const Icon(Icons.delete_outline, size: 18),
                    label: const Text('Clear Log'),
                  ),
                ],
              ),
              const SizedBox(height: 8),

              if (logs.isEmpty)
                Card(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 16,
                      vertical: 28,
                    ),
                    child: Column(
                      children: [
                        Icon(
                          Icons.history_toggle_off,
                          size: 40,
                          color: Theme.of(context).colorScheme.outline,
                        ),
                        const SizedBox(height: 8),
                        const Text(
                          'Belum ada log pengujian.',
                          style: TextStyle(fontWeight: FontWeight.w600),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          'Gunakan tombol Capture/Freeze di Halaman Scanner untuk menyimpan hasil ke log.',
                          textAlign: TextAlign.center,
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                      ],
                    ),
                  ),
                )
              else
                ...logs.map((entry) => _LogCard(
                      entry: entry,
                      formattedTime: _formatTime(entry.timestamp),
                    )),
            ],
          );
        },
      ),
    );
  }
}

class _LogCard extends StatelessWidget {
  final DetectionLogEntry entry;
  final String formattedTime;

  const _LogCard({
    required this.entry,
    required this.formattedTime,
  });

  @override
  Widget build(BuildContext context) {
    final badgeColor = switch (entry.status) {
      AccessStatus.waiting => Colors.blueGrey,
      AccessStatus.granted => const Color(0xFF16A34A),
      AccessStatus.denied => const Color(0xFFDC2626),
    };

    final detSummary = entry.detections.isEmpty
        ? 'Tidak ada wajah terdeteksi'
        : entry.detections
            .map((d) => '${classLabel(d.classId)} (${(d.confidence * 100).round()}%)')
            .join(', ');

    return Card(
      margin: const EdgeInsets.only(bottom: 10),
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                  decoration: BoxDecoration(
                    color: badgeColor,
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: Text(
                    accessShortLabel(entry.status),
                    style: const TextStyle(
                      color: Colors.white,
                      fontWeight: FontWeight.w700,
                      fontSize: 11,
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                Text(
                  entry.source,
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                const Spacer(),
                Text(
                  '${entry.inferenceMs} ms',
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                        fontWeight: FontWeight.w600,
                        fontFeatures: const [FontFeature.tabularFigures()],
                      ),
                ),
              ],
            ),
            const SizedBox(height: 6),
            Text(
              detSummary,
              style: const TextStyle(fontSize: 13),
            ),
            const SizedBox(height: 4),
            Text(
              '$formattedTime · Wajah: ${entry.detections.length}',
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        ),
      ),
    );
  }
}
