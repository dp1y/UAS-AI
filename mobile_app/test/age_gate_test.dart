import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mobile_app/models/detection_state.dart';
import 'package:mobile_app/screens/history_settings_screen.dart';
import 'package:mobile_app/src/rust/api/yolo.dart';
import 'package:mobile_app/widgets/status_banner.dart';

DetectionBox _box(int classId, double conf) => DetectionBox(
      x1: 0.1,
      y1: 0.1,
      x2: 0.5,
      y2: 0.5,
      classId: classId,
      confidence: conf,
    );

void main() {
  test('evaluateAccess enforces strict R13+ cinema policy', () {
    expect(evaluateAccess(const []), AccessStatus.waiting);
    expect(evaluateAccess([_box(1, 0.92)]), AccessStatus.granted);
    expect(evaluateAccess([_box(0, 0.88)]), AccessStatus.denied);
    expect(
      evaluateAccess([_box(1, 0.95), _box(0, 0.80)]),
      AccessStatus.denied,
    );
  });

  test('AppState clamps thresholds and manages logs', () {
    final state = AppState();
    expect(state.confThreshold, 0.50);
    expect(state.iouThreshold, 0.45);

    state.setConfThreshold(0.10);
    expect(state.confThreshold, 0.25);
    state.setConfThreshold(0.99);
    expect(state.confThreshold, 0.90);

    state.setIouThreshold(0.05);
    expect(state.iouThreshold, 0.20);
    state.setIouThreshold(0.95);
    expect(state.iouThreshold, 0.70);

    state.addLog(DetectionLogEntry(
      timestamp: DateTime(2026, 12, 14, 18, 0),
      source: 'Galeri',
      status: AccessStatus.granted,
      detections: [_box(1, 0.91)],
      inferenceMs: 42,
    ));
    expect(state.logs.length, 1);

    state.clearLogs();
    expect(state.logs, isEmpty);
  });

  testWidgets('StatusBanner shows exact R13+ status messages', (tester) async {
    for (final (status, expected) in [
      (AccessStatus.waiting, 'MENUNGGU WAJAH'),
      (AccessStatus.granted, 'AKSES DITERIMA (R13+)'),
      (AccessStatus.denied, 'AKSES DITOLAK / WAJIB PENDAMPING'),
    ]) {
      await tester.pumpWidget(MaterialApp(
        home: Scaffold(body: StatusBanner(status: status)),
      ));
      expect(find.text(expected), findsOneWidget);
    }
  });

  testWidgets('HistorySettingsScreen displays logs and clears them', (tester) async {
    final state = AppState();
    state.addLog(DetectionLogEntry(
      timestamp: DateTime(2026, 12, 14, 18, 30),
      source: 'Kamera Live',
      status: AccessStatus.denied,
      detections: [_box(1, 0.90), _box(0, 0.85)],
      inferenceMs: 48,
    ));

    await tester.pumpWidget(MaterialApp(
      home: HistorySettingsScreen(appState: state),
    ));

    expect(find.text('DITOLAK'), findsOneWidget);
    expect(find.text('48 ms'), findsOneWidget);
    expect(find.textContaining('Under_13 (85%)'), findsOneWidget);

    await tester.tap(find.text('Clear Log'));
    await tester.pumpAndSettle();
    expect(find.text('Belum ada log pengujian.'), findsOneWidget);
  });
}
