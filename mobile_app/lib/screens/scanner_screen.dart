import 'dart:async';
import 'dart:ui' as ui;

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:mobile_app/models/detection_state.dart';
import 'package:mobile_app/screens/history_settings_screen.dart';
import 'package:mobile_app/src/rust/api/yolo.dart';
import 'package:mobile_app/widgets/bbox_painter.dart';
import 'package:mobile_app/widgets/status_banner.dart';
import 'package:permission_handler/permission_handler.dart';

enum _ScanMode { liveCamera, gallery }

class ScannerScreen extends StatefulWidget {
  final AppState appState;

  const ScannerScreen({super.key, required this.appState});

  @override
  State<ScannerScreen> createState() => _ScannerScreenState();
}

class _ScannerScreenState extends State<ScannerScreen>
    with WidgetsBindingObserver {
  static const String _faceModelAssetPath = 'assets/models/face_det.onnx';
  static const String _ageModelAssetPath = 'assets/models/age_cls.onnx';
  static const MethodChannel _hapticsChannel =
      MethodChannel('com.uasai.mobile_app/haptics');

  _ScanMode _mode = _ScanMode.liveCamera;

  List<CameraDescription> _cameras = [];
  int _cameraIndex = 0;
  CameraController? _cameraController;
  String? _cameraError;

  bool _modelReady = false;
  String? _modelError;

  bool _isInferencing = false;
  DateTime _lastFrameTime = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime _lastVibrateTime = DateTime.fromMillisecondsSinceEpoch(0);

  // Frozen frame (Camera) atau foto terpilih (Galeri)
  Uint8List? _stillImageBytes;
  Size? _stillImageSize;

  List<DetectionBox> _detections = const [];
  AccessStatus _status = AccessStatus.waiting;
  int _inferenceMs = 0;

  final ImagePicker _picker = ImagePicker();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    widget.appState.addListener(_onSettingsChanged);
    _bootstrap();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    widget.appState.removeListener(_onSettingsChanged);
    _disposeCamera();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final controller = _cameraController;
    if (controller == null || !controller.value.isInitialized) return;
    if (state == AppLifecycleState.inactive) {
      _disposeCamera();
    } else if (state == AppLifecycleState.resumed &&
        _mode == _ScanMode.liveCamera &&
        _stillImageBytes == null) {
      _initCamera();
    }
  }

  Future<void> _bootstrap() async {
    await _loadModel();
    await _initCamera();
  }

  Future<void> _loadModel() async {
    try {
      final faceData = await rootBundle.load(_faceModelAssetPath);
      final ageData = await rootBundle.load(_ageModelAssetPath);
      final faceBytes = faceData.buffer.asUint8List(
        faceData.offsetInBytes,
        faceData.lengthInBytes,
      );
      final ageBytes = ageData.buffer.asUint8List(
        ageData.offsetInBytes,
        ageData.lengthInBytes,
      );
      await initModels(faceModelBytes: faceBytes, ageModelBytes: ageBytes);
      if (!mounted) return;
      setState(() {
        _modelReady = true;
        _modelError = null;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _modelReady = false;
        _modelError =
            'Model ONNX belum tersedia di assets/models/ (face_det.onnx & age_cls.onnx).';
      });
    }
  }

  Future<void> _initCamera() async {
    if (_mode != _ScanMode.liveCamera) return;
    final perm = await Permission.camera.request();
    if (!perm.isGranted) {
      if (!mounted) return;
      setState(() {
        _cameraError = 'Izin kamera ditolak. Aktifkan izin kamera di pengaturan perangkat.';
      });
      return;
    }

    try {
      if (_cameras.isEmpty) {
        _cameras = await availableCameras();
      }
      if (_cameras.isEmpty) {
        if (!mounted) return;
        setState(() => _cameraError = 'Kamera tidak ditemukan pada perangkat ini.');
        return;
      }

      await _disposeCamera();
      final selected = _cameras[_cameraIndex % _cameras.length];
      final controller = CameraController(
        selected,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );
      await controller.initialize();
      if (!mounted) {
        await controller.dispose();
        return;
      }

      setState(() {
        _cameraController = controller;
        _cameraError = null;
      });

      await controller.startImageStream(_onCameraFrame);
    } catch (e) {
      if (!mounted) return;
      setState(() => _cameraError = 'Gagal membuka kamera: $e');
    }
  }

  Future<void> _disposeCamera() async {
    final controller = _cameraController;
    _cameraController = null;
    if (controller == null) return;
    try {
      if (controller.value.isStreamingImages) {
        await controller.stopImageStream();
      }
    } catch (_) {}
    await controller.dispose();
  }

  void _onSettingsChanged() {
    // Re-run inferensi jika sedang menampilkan foto statis (Galeri / Freeze)
    final bytes = _stillImageBytes;
    if (bytes != null && _modelReady && !_isInferencing) {
      _runStillInference(bytes, saveToLog: false, sourceLabel: '');
    }
  }

  void _onCameraFrame(CameraImage image) {
    if (!_modelReady || _isInferencing || _stillImageBytes != null) return;
    if (_mode != _ScanMode.liveCamera) return;

    final now = DateTime.now();
    // ponytail: minimal 30ms cooldown; _isInferencing already prevents frame queuing.
    if (now.difference(_lastFrameTime).inMilliseconds < 30) return;
    if (image.planes.length < 3) return;

    _isInferencing = true;
    _lastFrameTime = now;

    final camera = _cameras[_cameraIndex % _cameras.length];
    final yBytes = Uint8List.fromList(image.planes[0].bytes);
    final uBytes = Uint8List.fromList(image.planes[1].bytes);
    final vBytes = Uint8List.fromList(image.planes[2].bytes);
    final yRowStride = image.planes[0].bytesPerRow;
    final uvRowStride = image.planes[1].bytesPerRow;
    final uvPixelStride = image.planes[1].bytesPerPixel ?? 1;
    final mirrorX = camera.lensDirection == CameraLensDirection.front;

    final sw = Stopwatch()..start();
    detectYuv420(
      yPlane: yBytes,
      uPlane: uBytes,
      vPlane: vBytes,
      width: image.width,
      height: image.height,
      yRowStride: yRowStride,
      uvRowStride: uvRowStride,
      uvPixelStride: uvPixelStride,
      rotationDegrees: camera.sensorOrientation,
      mirrorX: mirrorX,
      confThresh: widget.appState.confThreshold,
      iouThresh: widget.appState.iouThreshold,
    ).then((boxes) {
      sw.stop();
      if (!mounted || _stillImageBytes != null || _mode != _ScanMode.liveCamera) {
        return;
      }
      _applyDetectionResult(boxes, sw.elapsedMilliseconds);
    }).catchError((_) {
      // Abaikan frame gagal agar stream live tetap berjalan mulus
    }).whenComplete(() {
      _isInferencing = false;
    });
  }

  void _applyDetectionResult(
    List<DetectionBox> boxes,
    int elapsedMs, {
    bool forceVibrate = false,
  }) {
    final nextStatus = evaluateAccess(boxes);
    final now = DateTime.now();
    if (nextStatus == AccessStatus.denied &&
        (forceVibrate ||
            _status != AccessStatus.denied ||
            now.difference(_lastVibrateTime).inMilliseconds >= 1500)) {
      _lastVibrateTime = now;
      _hapticsChannel
          .invokeMethod<void>('vibrateAlert')
          .catchError((_) => HapticFeedback.vibrate());
    }

    setState(() {
      _detections = boxes;
      _status = nextStatus;
      _inferenceMs = elapsedMs;
    });
  }

  Future<Size> _decodeImageSize(Uint8List bytes) async {
    final codec = await ui.instantiateImageCodec(bytes);
    final frame = await codec.getNextFrame();
    final size = Size(
      frame.image.width.toDouble(),
      frame.image.height.toDouble(),
    );
    frame.image.dispose();
    codec.dispose();
    return size;
  }

  Future<void> _runStillInference(
    Uint8List bytes, {
    required bool saveToLog,
    required String sourceLabel,
  }) async {
    final imgSize = await _decodeImageSize(bytes);
    if (!mounted) return;
    setState(() {
      _stillImageBytes = bytes;
      _stillImageSize = imgSize;
    });

    if (!_modelReady) return;
    _isInferencing = true;
    final sw = Stopwatch()..start();
    try {
      final boxes = await detectImage(
        imageBytes: bytes,
        confThresh: widget.appState.confThreshold,
        iouThresh: widget.appState.iouThreshold,
      );
      sw.stop();
      if (!mounted) return;
      _applyDetectionResult(boxes, sw.elapsedMilliseconds, forceVibrate: true);
      if (saveToLog) {
        _saveCurrentToLog(sourceLabel);
      }
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Inferensi gagal: $e')),
      );
    } finally {
      _isInferencing = false;
    }
  }

  void _saveCurrentToLog(String source) {
    widget.appState.addLog(
      DetectionLogEntry(
        timestamp: DateTime.now(),
        source: source,
        status: _status,
        detections: List<DetectionBox>.from(_detections),
        inferenceMs: _inferenceMs,
      ),
    );
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          'Tersimpan ke Log ($source · ${accessShortLabel(_status)})',
        ),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  Future<void> _switchMode(_ScanMode next) async {
    if (_mode == next) return;
    setState(() {
      _mode = next;
      _stillImageBytes = null;
      _stillImageSize = null;
      _detections = const [];
      _status = AccessStatus.waiting;
      _inferenceMs = 0;
    });

    if (next == _ScanMode.liveCamera) {
      await _initCamera();
    } else {
      await _disposeCamera();
      await _pickFromGallery();
    }
  }

  Future<void> _pickFromGallery() async {
    final file = await _picker.pickImage(
      source: ImageSource.gallery,
      maxWidth: 1280,
      maxHeight: 1280,
    );
    if (file == null) return;
    final bytes = await file.readAsBytes();
    await _runStillInference(
      bytes,
      saveToLog: false,
      sourceLabel: 'Galeri',
    );
  }

  Future<void> _onCaptureOrFreeze() async {
    if (_mode == _ScanMode.gallery) {
      if (_stillImageBytes == null) {
        await _pickFromGallery();
        return;
      }
      _saveCurrentToLog('Galeri');
      return;
    }

    // Mode Live Camera: unfreeze jika sedang frozen
    if (_stillImageBytes != null) {
      setState(() {
        _stillImageBytes = null;
        _stillImageSize = null;
      });
      final ctrl = _cameraController;
      if (ctrl != null && ctrl.value.isInitialized && !ctrl.value.isStreamingImages) {
        await ctrl.startImageStream(_onCameraFrame);
      }
      return;
    }

    // Freeze frame kamera & simpan ke log
    final ctrl = _cameraController;
    if (ctrl == null || !ctrl.value.isInitialized) return;
    try {
      if (ctrl.value.isStreamingImages) {
        await ctrl.stopImageStream();
      }
      final photo = await ctrl.takePicture();
      final bytes = await photo.readAsBytes();
      await _runStillInference(
        bytes,
        saveToLog: true,
        sourceLabel: 'Kamera Live',
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Gagal mengambil frame: $e')),
      );
    }
  }

  Future<void> _switchCamera() async {
    if (_cameras.length < 2 || _mode != _ScanMode.liveCamera) return;
    setState(() {
      _cameraIndex = (_cameraIndex + 1) % _cameras.length;
      _stillImageBytes = null;
      _stillImageSize = null;
      _detections = const [];
      _status = AccessStatus.waiting;
    });
    await _initCamera();
  }

  void _openHistorySettings() {
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => HistorySettingsScreen(appState: widget.appState),
      ),
    );
  }

  Widget _buildViewport() {
    // Tampilkan foto statis (Galeri atau Frame Frozen)
    if (_stillImageBytes != null) {
      return Stack(
        fit: StackFit.expand,
        children: [
          Image.memory(
            _stillImageBytes!,
            fit: BoxFit.contain,
            gaplessPlayback: true,
          ),
          CustomPaint(
            painter: BBoxPainter(
              detections: _detections,
              sourceSize: _stillImageSize,
              fit: BoxFit.contain,
            ),
          ),
          if (_mode == _ScanMode.liveCamera)
            Positioned(
              top: 12,
              right: 12,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                decoration: BoxDecoration(
                  color: Colors.black87,
                  borderRadius: BorderRadius.circular(16),
                ),
                child: const Text(
                  'FRAME DIBEKUKAN',
                  style: TextStyle(
                    color: Colors.amber,
                    fontSize: 11,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ),
        ],
      );
    }

    if (_mode == _ScanMode.gallery) {
      return Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.photo_library_outlined, size: 56, color: Colors.white54),
            const SizedBox(height: 12),
            const Text(
              'Belum ada foto dipilih',
              style: TextStyle(color: Colors.white70, fontSize: 15),
            ),
            const SizedBox(height: 12),
            FilledButton.icon(
              onPressed: _pickFromGallery,
              icon: const Icon(Icons.upload_file),
              label: const Text('Pilih Foto dari Galeri'),
            ),
          ],
        ),
      );
    }

    // Mode Live Camera
    if (_cameraError != null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.videocam_off_outlined, size: 48, color: Colors.white54),
              const SizedBox(height: 12),
              Text(
                _cameraError!,
                textAlign: TextAlign.center,
                style: const TextStyle(color: Colors.white70),
              ),
              const SizedBox(height: 12),
              OutlinedButton.icon(
                onPressed: _initCamera,
                icon: const Icon(Icons.refresh),
                label: const Text('Coba Lagi'),
              ),
            ],
          ),
        ),
      );
    }

    final ctrl = _cameraController;
    if (ctrl == null || !ctrl.value.isInitialized) {
      return const Center(child: CircularProgressIndicator());
    }

    // previewSize kamera Android dilaporkan landscape; dalam mode portrait aspek rasio tegak = 1 / aspectRatio
    final uprightRatio = 1.0 / ctrl.value.aspectRatio;
    return Center(
      child: AspectRatio(
        aspectRatio: uprightRatio,
        child: Stack(
          fit: StackFit.expand,
          children: [
            CameraPreview(ctrl),
            CustomPaint(
              painter: BBoxPainter(detections: _detections),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final isFrozen = _mode == _ScanMode.liveCamera && _stillImageBytes != null;

    return Scaffold(
      backgroundColor: Colors.black,
      body: Column(
        children: [
          // Status Banner (Top)
          StatusBanner(
            status: _status,
            warningMessage: _modelError,
          ),

          // Viewport Utama (70% layar)
          Expanded(
            flex: 7,
            child: Container(
              width: double.infinity,
              color: Colors.black,
              child: _buildViewport(),
            ),
          ),

          // Kontrol Bawah (30% layar)
          Expanded(
            flex: 3,
            child: Container(
              width: double.infinity,
              decoration: BoxDecoration(
                color: Theme.of(context).colorScheme.surface,
                borderRadius: const BorderRadius.vertical(top: Radius.circular(20)),
              ),
              child: SafeArea(
                top: false,
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(16, 12, 16, 10),
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      // Toggle Live Camera vs Upload Galeri
                      SegmentedButton<_ScanMode>(
                        segments: const [
                          ButtonSegment(
                            value: _ScanMode.liveCamera,
                            icon: Icon(Icons.videocam_outlined),
                            label: Text('Live Camera'),
                          ),
                          ButtonSegment(
                            value: _ScanMode.gallery,
                            icon: Icon(Icons.photo_library_outlined),
                            label: Text('Upload Galeri'),
                          ),
                        ],
                        selected: {_mode},
                        onSelectionChanged: (sel) => _switchMode(sel.first),
                      ),

                      // Tombol Utama: Switch Camera, Capture/Freeze, Ganti Foto
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                        children: [
                          IconButton.filledTonal(
                            tooltip: 'Switch Camera (Depan/Belakang)',
                            onPressed:
                                _mode == _ScanMode.liveCamera && _cameras.length >= 2
                                    ? _switchCamera
                                    : null,
                            icon: const Icon(Icons.cameraswitch_rounded),
                          ),
                          FilledButton.icon(
                            style: FilledButton.styleFrom(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 22,
                                vertical: 12,
                              ),
                            ),
                            onPressed: _onCaptureOrFreeze,
                            icon: Icon(
                              _mode == _ScanMode.gallery
                                  ? (_stillImageBytes == null
                                      ? Icons.photo_library
                                      : Icons.save_alt_rounded)
                                  : (isFrozen
                                      ? Icons.play_arrow_rounded
                                      : Icons.camera_alt_rounded),
                            ),
                            label: Text(
                              _mode == _ScanMode.gallery
                                  ? (_stillImageBytes == null
                                      ? 'Pilih Foto'
                                      : 'Simpan ke Log')
                                  : (isFrozen ? 'Lanjut Live' : 'Capture / Freeze'),
                            ),
                          ),
                          IconButton.filledTonal(
                            tooltip: _mode == _ScanMode.gallery
                                ? 'Ganti Foto Galeri'
                                : 'Muat Ulang Model',
                            onPressed: _mode == _ScanMode.gallery
                                ? _pickFromGallery
                                : _loadModel,
                            icon: Icon(
                              _mode == _ScanMode.gallery
                                  ? Icons.add_photo_alternate_outlined
                                  : Icons.memory_rounded,
                            ),
                          ),
                        ],
                      ),

                      // Info Bar: Jumlah wajah & tombol ke Halaman 2
                      ListenableBuilder(
                        listenable: widget.appState,
                        builder: (context, _) {
                          final logCount = widget.appState.logs.length;
                          return Row(
                            children: [
                              _InfoChip(
                                icon: Icons.face_rounded,
                                label: 'Wajah: ${_detections.length}',
                              ),
                              const Spacer(),
                              FilledButton.tonalIcon(
                                onPressed: _openHistorySettings,
                                icon: const Icon(Icons.tune_rounded, size: 18),
                                label: Text(
                                  logCount > 0 ? 'Log ($logCount)' : 'Pengaturan',
                                ),
                              ),
                            ],
                          );
                        },
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _InfoChip extends StatelessWidget {
  final IconData icon;
  final String label;

  const _InfoChip({required this.icon, required this.label});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: Theme.of(context).colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(10),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 15),
          const SizedBox(width: 5),
          Text(
            label,
            style: const TextStyle(
              fontSize: 12,
              fontWeight: FontWeight.w600,
              fontFeatures: [FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}
