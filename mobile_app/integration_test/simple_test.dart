import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:mobile_app/models/detection_state.dart';
import 'package:mobile_app/src/rust/api/yolo.dart';
import 'package:mobile_app/src/rust/frb_generated.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  setUpAll(() async => await RustLib.init());

  testWidgets('Rust bridge initializes cleanly', (WidgetTester tester) async {
    expect(isModelLoaded(), isFalse);
    expect(evaluateAccess(const []), AccessStatus.waiting);
  });
}
