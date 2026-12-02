import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_application_1/main.dart';

void main() {
  testWidgets('Mining Co-Pilot smoke test', (WidgetTester tester) async {
    // Build app and trigger frame
    await tester.pumpWidget(const MiningCoPilotApp());
    await tester.pumpAndSettle();

    // Verify app title in AppBar
    expect(find.text('LangChain Chat'), findsOneWidget);

    // Verify welcome message is displayed
    expect(find.byType(TextField), findsOneWidget);
    expect(find.byIcon(Icons.send_rounded), findsOneWidget);
    expect(find.byIcon(Icons.attach_file), findsOneWidget);
  });
}
