import 'package:flutter/material.dart';
import 'package:mobile_app/models/detection_state.dart';
import 'package:mobile_app/screens/scanner_screen.dart';
import 'package:mobile_app/src/rust/frb_generated.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await RustLib.init();
  runApp(AgeGateApp(appState: AppState()));
}

class AgeGateApp extends StatelessWidget {
  final AppState appState;

  const AgeGateApp({super.key, required this.appState});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Age Check 13+ (YOLO + Rust)',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF0F766E),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: ScannerScreen(appState: appState),
    );
  }
}
