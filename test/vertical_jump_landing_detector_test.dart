import 'package:flutter_test/flutter_test.dart';
import 'package:athletiq/screens/fitness/vertical_jump_landing_detector.dart';

void main() {
  group('VerticalJumpLandingDetector', () {
    test('automatically detects takeoff and a stable landing', () {
      final detector = VerticalJumpLandingDetector();
      final detectedFrames = _runDetector(detector, _jumpPositions);

      expect(detectedFrames, [15]);
      expect(detector.hasDetectedLanding, isTrue);
    });

    test('tracks one visible leg and tolerates temporary landmark loss', () {
      final detector = VerticalJumpLandingDetector();
      final positions = List<double>.from(_jumpPositions);
      positions[8] = double.nan;
      positions[9] = double.nan;
      final detectedFrames = <int>[];

      for (var index = 0; index < positions.length; index++) {
        final landmarks = positions[index].isNaN
            ? <String, Map<String, double>>{}
            : _landmarks(positions[index], includeRightLeg: false);
        if (detector.addFrame(landmarks, index * 50, frameValid: index != 10)) {
          detectedFrames.add(index);
        }
      }

      expect(detectedFrames, [15]);
    });

    test('does not complete without takeoff or a detectable landing', () {
      final noJumpDetector = VerticalJumpLandingDetector();
      final noJump = List<double>.filled(18, 0.9);
      expect(_runDetector(noJumpDetector, noJump), isEmpty);

      final noLandingDetector = VerticalJumpLandingDetector();
      final noLanding = List<double>.from(_jumpPositions);
      noLanding.replaceRange(10, noLanding.length, List<double>.filled(8, 0.7));
      expect(_runDetector(noLandingDetector, noLanding), isEmpty);
    });

    test('ignores later movement after the original athlete lands', () {
      final detector = VerticalJumpLandingDetector();
      final detectedFrames = _runDetector(detector, _jumpPositions);
      final otherPersonMovement = List<double>.filled(10, 0.65);

      for (var index = 0; index < otherPersonMovement.length; index++) {
        expect(
          detector.addFrame(
            _landmarks(otherPersonMovement[index]),
            (_jumpPositions.length + index) * 50,
          ),
          isFalse,
        );
      }

      expect(detectedFrames, [15]);
    });

    test('requires monotonically increasing frame timestamps', () {
      final detector = VerticalJumpLandingDetector();
      final landmarks = _landmarks(0.9);

      for (var index = 0; index < 6; index++) {
        detector.addFrame(landmarks, index * 50);
      }
      detector.addFrame(_landmarks(0.85), 250);
      detector.addFrame(_landmarks(0.8), 200);

      expect(detector.addFrame(_landmarks(0.75), 300), isFalse);
      expect(detector.hasDetectedLanding, isFalse);
    });
  });
}

const _jumpPositions = [
  0.90,
  0.90,
  0.90,
  0.90,
  0.90,
  0.90,
  0.85,
  0.80,
  0.75,
  0.70,
  0.75,
  0.80,
  0.85,
  0.90,
  0.90,
  0.90,
];

List<int> _runDetector(
  VerticalJumpLandingDetector detector,
  List<double> positions,
) {
  final detectedFrames = <int>[];
  for (var index = 0; index < positions.length; index++) {
    if (detector.addFrame(_landmarks(positions[index]), index * 50)) {
      detectedFrames.add(index);
    }
  }
  return detectedFrames;
}

Map<String, Map<String, double>> _landmarks(
  double footY, {
  bool includeRightLeg = true,
}) {
  final landmarks = <String, Map<String, double>>{};
  for (final side
      in includeRightLeg ? const ['left', 'right'] : const ['left']) {
    for (final part in const ['ankle', 'heel', 'foot_index']) {
      landmarks['${side}_$part'] = {
        'x': side == 'left' ? 0.45 : 0.55,
        'y': footY,
        'visibility': 0.95,
      };
    }
  }
  return landmarks;
}
