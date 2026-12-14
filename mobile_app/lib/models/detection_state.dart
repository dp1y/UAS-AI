import 'package:flutter/foundation.dart';
import 'package:mobile_app/src/rust/api/yolo.dart';

enum AccessStatus { waiting, granted, denied }

AccessStatus evaluateAccess(List<DetectionBox> detections) {
  if (detections.isEmpty) return AccessStatus.waiting;
  return detections.any((d) => d.classId == 0)
      ? AccessStatus.denied
      : AccessStatus.granted;
}

String classLabel(int classId) => classId == 0 ? 'Under_13' : '13_Plus';

String accessShortLabel(AccessStatus status) {
  switch (status) {
    case AccessStatus.waiting:
      return 'MENUNGGU';
    case AccessStatus.granted:
      return 'DITERIMA';
    case AccessStatus.denied:
      return 'DITOLAK';
  }
}

class DetectionLogEntry {
  final DateTime timestamp;
  final String source;
  final AccessStatus status;
  final List<DetectionBox> detections;
  final int inferenceMs;

  const DetectionLogEntry({
    required this.timestamp,
    required this.source,
    required this.status,
    required this.detections,
    required this.inferenceMs,
  });
}

class AppState extends ChangeNotifier {
  static const double defaultConfThreshold = 0.50;
  static const double defaultIouThreshold = 0.45;

  double _confThreshold = defaultConfThreshold;
  double _iouThreshold = defaultIouThreshold;
  final List<DetectionLogEntry> _logs = [];

  double get confThreshold => _confThreshold;
  double get iouThreshold => _iouThreshold;
  List<DetectionLogEntry> get logs => List.unmodifiable(_logs);

  void setConfThreshold(double value) {
    final clamped = value.clamp(0.25, 0.90);
    if ((clamped - _confThreshold).abs() < 1e-4) return;
    _confThreshold = clamped;
    notifyListeners();
  }

  void setIouThreshold(double value) {
    final clamped = value.clamp(0.20, 0.70);
    if ((clamped - _iouThreshold).abs() < 1e-4) return;
    _iouThreshold = clamped;
    notifyListeners();
  }

  void resetThresholds() {
    _confThreshold = defaultConfThreshold;
    _iouThreshold = defaultIouThreshold;
    notifyListeners();
  }

  void addLog(DetectionLogEntry entry) {
    _logs.insert(0, entry);
    notifyListeners();
  }

  void clearLogs() {
    _logs.clear();
    notifyListeners();
  }
}
