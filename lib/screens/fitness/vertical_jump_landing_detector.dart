class VerticalJumpLandingDetector {
  static const int _baselineFramesRequired = 6;
  static const double _visibilityThreshold = 0.5;
  static const double _minimumTakeoffThreshold = 0.035;
  static const double _landingThreshold = 0.025;
  static const int _maxConfirmationGapMs = 300;

  final Map<String, List<double>> _baselineCandidates = {
    'left': [],
    'right': [],
  };
  final Map<String, int> _supportingLandmarkCounts = {'left': 0, 'right': 0};

  String? _trackedSide;
  double? _baselineY;
  double _takeoffThreshold = _minimumTakeoffThreshold;
  _FootSample? _previousSample;
  int? _lastFrameTimestampMs;
  int _landingFrames = 0;
  int _airborneFrames = 0;
  bool _takeoffDetected = false;
  bool _baselineRejected = false;

  bool get hasDetectedLanding => _landingFrames >= 3;

  bool addFrame(
    Map<String, Map<String, double>> landmarks,
    int timestampMs, {
    bool frameValid = true,
  }) {
    if (hasDetectedLanding) return false;
    final previousTimestamp = _lastFrameTimestampMs;
    if (previousTimestamp != null && timestampMs <= previousTimestamp) {
      return false;
    }
    _lastFrameTimestampMs = timestampMs;

    if (_baselineRejected) return false;
    if (!frameValid) {
      if (previousTimestamp != null &&
          timestampMs - previousTimestamp > _maxConfirmationGapMs) {
        _landingFrames = 0;
      }
      return false;
    }
    if (_baselineY == null) {
      _collectBaselineCandidates(landmarks);
      return false;
    }

    final foot = _footY(landmarks, _trackedSide!);
    if (foot == null) {
      if (previousTimestamp != null &&
          timestampMs - previousTimestamp > _maxConfirmationGapMs) {
        _landingFrames = 0;
      }
      return false;
    }

    final baselineY = _baselineY!;
    final previousSample = _previousSample;
    if (!_takeoffDetected) {
      final isLifted = foot.$1 <= baselineY - _takeoffThreshold;
      if (isLifted &&
          previousSample != null &&
          previousSample.y <= baselineY - _takeoffThreshold &&
          timestampMs - previousSample.timestampMs <= _maxConfirmationGapMs) {
        _takeoffDetected = true;
        _airborneFrames = 2;
      }
      _previousSample = _FootSample(foot.$1, timestampMs);
      return false;
    }

    _airborneFrames++;
    final isLanded = (foot.$1 - baselineY).abs() <= _landingThreshold;
    if (isLanded &&
        previousSample != null &&
        timestampMs - previousSample.timestampMs <= _maxConfirmationGapMs) {
      _landingFrames++;
    } else if (isLanded) {
      _landingFrames = 1;
    } else {
      _landingFrames = 0;
    }
    _previousSample = _FootSample(foot.$1, timestampMs);
    return hasDetectedLanding && _airborneFrames >= 3;
  }

  void _collectBaselineCandidates(Map<String, Map<String, double>> landmarks) {
    for (final side in const ['left', 'right']) {
      final foot = _footY(landmarks, side);
      if (foot == null) continue;
      _baselineCandidates[side]!.add(foot.$1);
      _supportingLandmarkCounts[side] =
          _supportingLandmarkCounts[side]! + foot.$2;
    }

    final bestSide = _selectTrackedSide();
    if (bestSide == null ||
        _baselineCandidates[bestSide]!.length < _baselineFramesRequired) {
      return;
    }

    final baselineSamples =
        _baselineCandidates[bestSide]!.take(_baselineFramesRequired).toList()
          ..sort();
    final spread = baselineSamples.last - baselineSamples.first;
    if (spread > _landingThreshold) {
      _baselineRejected = true;
      return;
    }
    if (spread * 3.0 > _takeoffThreshold) {
      _takeoffThreshold = spread * 3.0;
    }
    _trackedSide = bestSide;
    _baselineY = (baselineSamples[2] + baselineSamples[3]) / 2.0;
  }

  String? _selectTrackedSide() {
    final leftCount = _baselineCandidates['left']!.length;
    final rightCount = _baselineCandidates['right']!.length;
    if (leftCount == 0 && rightCount == 0) return null;
    if (leftCount != rightCount) {
      return leftCount > rightCount ? 'left' : 'right';
    }
    return _supportingLandmarkCounts['right']! >
            _supportingLandmarkCounts['left']!
        ? 'right'
        : 'left';
  }

  (double, int)? _footY(
    Map<String, Map<String, double>> landmarks,
    String side,
  ) {
    final yValues = <double>[];
    for (final part in const ['ankle', 'heel', 'foot_index']) {
      final landmark = landmarks['${side}_$part'];
      if (landmark == null) continue;
      final x = landmark['x'] ?? -1.0;
      final y = landmark['y'] ?? -1.0;
      final visibility = landmark['visibility'] ?? 0.0;
      if (visibility >= _visibilityThreshold &&
          x >= 0.0 &&
          x <= 1.0 &&
          y >= 0.0 &&
          y <= 1.0) {
        yValues.add(y);
      }
    }
    if (yValues.isEmpty) return null;
    yValues.sort();
    final middle = yValues.length ~/ 2;
    final median = yValues.length.isOdd
        ? yValues[middle]
        : (yValues[middle - 1] + yValues[middle]) / 2.0;
    return (median, yValues.length);
  }
}

class _FootSample {
  const _FootSample(this.y, this.timestampMs);

  final double y;
  final int timestampMs;
}
