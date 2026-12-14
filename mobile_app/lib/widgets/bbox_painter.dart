import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:mobile_app/models/detection_state.dart';
import 'package:mobile_app/src/rust/api/yolo.dart';

class BBoxPainter extends CustomPainter {
  final List<DetectionBox> detections;
  final Size? sourceSize;
  final BoxFit fit;

  const BBoxPainter({
    required this.detections,
    this.sourceSize,
    this.fit = BoxFit.contain,
  });

  Rect _computeImageRect(Size canvasSize) {
    final src = sourceSize;
    if (src == null || src.width <= 0 || src.height <= 0) {
      return Offset.zero & canvasSize;
    }
    final fitted = applyBoxFit(fit, src, canvasSize);
    final dst = fitted.destination;
    final dx = (canvasSize.width - dst.width) / 2.0;
    final dy = (canvasSize.height - dst.height) / 2.0;
    return Rect.fromLTWH(dx, dy, dst.width, dst.height);
  }

  @override
  void paint(Canvas canvas, Size size) {
    if (detections.isEmpty) return;

    canvas.save();
    canvas.clipRect(Offset.zero & size);
    final imgRect = _computeImageRect(size);

    for (final det in detections) {
      final isUnder13 = det.classId == 0;
      final color = isUnder13 ? const Color(0xFFEF4444) : const Color(0xFF22C55E);

      final rect = Rect.fromLTRB(
        imgRect.left + det.x1 * imgRect.width,
        imgRect.top + det.y1 * imgRect.height,
        imgRect.left + det.x2 * imgRect.width,
        imgRect.top + det.y2 * imgRect.height,
      );

      final boxPaint = Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3.0;
      canvas.drawRRect(
        RRect.fromRectAndRadius(rect, const Radius.circular(6)),
        boxPaint,
      );

      final pct = (det.confidence * 100).round();
      final label = '${classLabel(det.classId)} $pct%';
      final tp = TextPainter(
        text: TextSpan(
          text: label,
          style: const TextStyle(
            color: Colors.white,
            fontSize: 12,
            fontWeight: FontWeight.w700,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();

      const padH = 6.0;
      const padV = 3.0;
      final pillW = tp.width + padH * 2;
      final pillH = tp.height + padV * 2;
      final pillLeft =
          rect.left.clamp(0.0, math.max(0.0, size.width - pillW)).toDouble();
      final pillTop = rect.top >= pillH + 2 ? rect.top - pillH - 2 : rect.top + 2;

      final pillRect = Rect.fromLTWH(pillLeft, pillTop, pillW, pillH);
      canvas.drawRRect(
        RRect.fromRectAndRadius(pillRect, const Radius.circular(4)),
        Paint()..color = color,
      );
      tp.paint(canvas, Offset(pillLeft + padH, pillTop + padV));
    }

    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant BBoxPainter oldDelegate) {
    return oldDelegate.detections != detections ||
        oldDelegate.sourceSize != sourceSize ||
        oldDelegate.fit != fit;
  }
}
