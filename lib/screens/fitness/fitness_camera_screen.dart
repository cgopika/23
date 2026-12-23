import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart'
    show TargetPlatform, defaultTargetPlatform, kIsWeb;
import 'package:material_ui/material_ui.dart';
import 'package:permission_handler/permission_handler.dart';

import '../../services/api_service.dart';
import '../../services/fitness_service.dart';
import '../../theme/app_colors.dart';
import 'fitness_knowledge_data.dart';
import 'fitness_result_screen.dart';
import 'positioning_countdown_overlay.dart';
import 'vertical_jump_landing_detector.dart';

enum _DetectionPhase { searching, positioning, stabilizing, verified }

/// Live camera positioning verification, progress tracking, and verified
/// calculation screen for all 6 AthletiQ fitness assessments.
class FitnessCameraScreen extends StatefulWidget {
  const FitnessCameraScreen({
    super.key,
    required this.uid,
    required this.spec,
    this.exercise,
  });

  final String uid;
  final FitnessTestSpec spec;
  final StrengthExerciseSpec? exercise;

  @override
  State<FitnessCameraScreen> createState() => _FitnessCameraScreenState();
}

class _FitnessCameraScreenState extends State<FitnessCameraScreen>
    with WidgetsBindingObserver {
  final FitnessService _service = FitnessService();
  final _formKey = GlobalKey<FormState>();

  CameraController? _cameraController;
  List<CameraDescription> _availableCameras = const [];
  String? _selectedCameraName;
  bool _isInitializingCamera = false;
  bool _cameraReady = false;
  bool _insecureContext = false;
  bool _cameraUnavailable = false;
  bool _permissionDenied = false;
  bool _permissionPermanentlyDenied = false;
  bool _awaitingSettingsReturn = false;
  String? _cameraNotice;

  // Live AI positioning verification & continuous tracking state
  bool _checkingFrame = false;
  Timer? _positioningCountdownTimer;
  int? _positioningCountdownSeconds;
  bool _positioningPassed = false;
  bool _manualOverrideEnabled = false;
  String _detectorStatus = 'Looking for you...';
  Map<String, bool> _visibilityChecks = const {};
  Map<String, dynamic> _detectedAngles = const {};
  Map<String, Map<String, double>> _landmarks = const {};
  Map<String, Map<String, double>> _smoothedLandmarks = const {};
  List<List<String>> _skeletonConnections = const [];
  List<String> _unreliableLandmarks = const [];
  List<Map<String, String>> _postureCorrections = const [];
  String _movementStatus = 'waiting';
  bool _fullBodyVisible = false;
  int _landmarkCount = 0;

  // Detection stability (hysteresis + debounced single instruction cue)
  static const int _framesToConfirmAthlete = 3;
  static const int _framesToLoseAthlete = 8;
  static const int _framesToVerifyPosition = 6;
  static const int _framesToLoseVerification = 5;
  static const int _framesToSwitchCue = 4;
  static const double _landmarkSmoothAlpha = 0.55;

  _DetectionPhase _detectionPhase = _DetectionPhase.searching;
  int _consecutivePresentFrames = 0;
  int _consecutiveMissingFrames = 0;
  int _consecutivePassFrames = 0;
  int _consecutiveFailFrames = 0;
  String _candidateCue = '';
  int _candidateCueFrames = 0;
  String _stableCue = '';
  String _stableCueSeverity = 'info';
  DateTime _lastCueChangedAt = DateTime.fromMillisecondsSinceEpoch(0);
  bool _showTechnicalDetails = false;

  // Hands-free auto-start countdown & voice guidance state
  bool _autoStartEnabled = true;
  bool _autoStartPausedByUser = false;
  bool _voiceGuidanceEnabled = true;
  bool _autoStartRunning = false;
  int _countdownRunId = 0;
  int? _autoStartCountdownSeconds;
  String _lastSpokenText = '';
  DateTime _lastSpokenAt = DateTime.fromMillisecondsSinceEpoch(0);
  bool _spokenIntro = false;
  static const int _autoStartFailGraceFrames = 3;

  // Live on-device MediaPipe BlazePose + optional FastAPI sync state
  final bool _liveTrackingEnabled = true;
  bool _isStreamingFrames = false;
  bool _liveRequestInFlight = false;
  bool _backendSyncInFlight = false;
  DateTime _lastStreamFrameSent = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime _lastBackendSyncSent = DateTime.fromMillisecondsSinceEpoch(0);
  bool _backendConnected = false;
  int _consecutiveBackendErrors = 0;
  bool _videoRecordingMode = false;
  bool _isRecordingPoseSequence = false;
  final Stopwatch _poseSequenceClock = Stopwatch();
  final List<Map<String, dynamic>> _recordedObservations = [];
  VerticalJumpLandingDetector _verticalJumpLandingDetector =
      VerticalJumpLandingDetector();
  bool _autoCompletionTriggered = false;
  int _recordedFramesCount = 0;

  // Active assessment state
  bool _assessmentStarted = false;
  bool _isAnalyzing = false;
  bool _captureInterrupted = false;
  Timer? _countdownTimer;
  int _remainingSeconds = 30;
  int _wallTossCount = 0;

  // Real calibrated / verified test inputs (never hardcoded dummy values)
  final _inputA = TextEditingController();
  final _inputB = TextEditingController();
  final _inputC = TextEditingController();
  final _inputD = TextEditingController();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    unawaited(_bootstrapBackendAndCamera());
  }

  Future<void> _bootstrapBackendAndCamera() async {
    unawaited(_service.warmupOnDevicePose());
    unawaited(_probeBackend(showFeedback: false));
    await _initCamera();
    if (mounted && _cameraReady && !_spokenIntro && _voiceGuidanceEnabled) {
      _spokenIntro = true;
      Future<void>.delayed(const Duration(milliseconds: 700), () {
        if (mounted &&
            !_assessmentStarted &&
            _detectionPhase == _DetectionPhase.searching) {
          _speakCue(_cameraPlacementHint(), force: true);
        }
      });
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _countdownTimer?.cancel();
    _positioningCountdownTimer?.cancel();
    _countdownRunId++;
    _autoStartRunning = false;
    _poseSequenceClock.stop();
    unawaited(_service.stopGuidanceSpeech());
    final controller = _cameraController;
    _cameraController = null;
    if (controller != null) {
      unawaited(
        _safeStopStream(controller)
            .whenComplete(controller.dispose)
            .whenComplete(_service.closeOnDevicePose),
      );
    } else {
      unawaited(_service.closeOnDevicePose());
    }
    _inputA.dispose();
    _inputB.dispose();
    _inputC.dispose();
    _inputD.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed) {
      if (_positioningCountdownSeconds != null) {
        _cancelPositioningCountdown();
      }
      if (_autoStartCountdownSeconds != null) {
        _cancelAutoStartCountdown(pausedByUser: false, silent: true);
      }
      unawaited(_service.stopGuidanceSpeech());
      final controller = _cameraController;
      if (controller != null) {
        unawaited(_safeStopStream(controller));
      }
      if (controller?.value.isRecordingVideo == true) {
        _captureInterrupted = true;
        if (mounted) {
          setState(() {
            _assessmentStarted = false;
            _videoRecordingMode = false;
          });
        }
        unawaited(
          controller!.stopVideoRecording().then<void>(
            (_) {},
            onError: (Object error, StackTrace stackTrace) {
              debugPrint(
                'Interrupted video capture could not be stopped: $error',
              );
            },
          ),
        );
      }
      return;
    }
    if (_captureInterrupted && mounted) {
      _captureInterrupted = false;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'Camera capture was interrupted. Start a new attempt; no result was generated.',
          ),
        ),
      );
    }
    if (_cameraReady || _isInitializingCamera) return;
    if (_awaitingSettingsReturn ||
        _permissionDenied ||
        _insecureContext ||
        _cameraUnavailable) {
      _awaitingSettingsReturn = false;
      _initCamera();
    }
  }

  bool _isSecureWebContext() {
    if (!kIsWeb) return true;
    final scheme = Uri.base.scheme.toLowerCase();
    final host = Uri.base.host.toLowerCase();
    return scheme == 'https' ||
        host == 'localhost' ||
        host == '127.0.0.1' ||
        host == '[::1]';
  }

  String _currentOriginLabel() {
    final base = Uri.base;
    if (base.host.isEmpty) return base.scheme;
    final portPart = base.hasPort ? ':${base.port}' : '';
    return '${base.scheme}://${base.host}$portPart';
  }

  Future<void> _openSettings() async {
    if (kIsWeb) return;
    _awaitingSettingsReturn = true;
    final opened = await openAppSettings();
    if (!opened && mounted) {
      _awaitingSettingsReturn = false;
      setState(() {
        _cameraNotice = 'Could not open device settings automatically. Open Settings manually, allow Camera access for AthletiQ, then tap Retry Camera Permission.';
      });
    }
  }

  void _handleCameraError(String? code, String? description) {
    final normalizedCode = (code ?? '').toLowerCase();
    final normalizedDesc = (description ?? '').toLowerCase();

    final isSecurityIssue =
        normalizedCode == 'securityerror' ||
        normalizedDesc.contains('secure context') ||
        normalizedDesc.contains('only secure origins') ||
        normalizedDesc.contains('mediadevices') ||
        (kIsWeb && !_isSecureWebContext());

    if (isSecurityIssue) {
      setState(() {
        _insecureContext = true;
        _cameraUnavailable = false;
        _permissionDenied = false;
        _permissionPermanentlyDenied = false;
        _cameraNotice =
            'Live camera access is blocked because this page is loaded over an insecure connection (${_currentOriginLabel()}). This is not a camera permission error.';
      });
      return;
    }

    final isPermanentlyBlocked =
        normalizedCode == 'cameraaccessdeniedwithoutprompt' ||
        normalizedCode == 'cameraaccessrestricted' ||
        normalizedCode == 'permissiondenied';

    final isDenied =
        isPermanentlyBlocked ||
        normalizedCode == 'cameraaccessdenied' ||
        normalizedCode == 'notallowederror' ||
        normalizedDesc.contains('permission denied') ||
        normalizedDesc.contains('not allowed');

    if (isDenied) {
      setState(() {
        _permissionDenied = true;
        _permissionPermanentlyDenied = isPermanentlyBlocked;
        _cameraNotice = kIsWeb
            ? 'Camera access is blocked in your browser. Enable Camera permission for this site, then tap Retry Camera Permission.'
            : isPermanentlyBlocked
            ? 'Camera permission is disabled for AthletiQ. Open app settings to allow camera access, then return to AthletiQ.'
            : 'Camera permission is required for live positioning verification. Tap Retry Camera Permission to allow access.';
      });
      return;
    }

    final isNotFound =
        normalizedCode == 'cameranotfound' || normalizedCode == 'notfounderror';
    final isInUse =
        normalizedCode == 'notreadableerror' ||
        normalizedCode == 'trackstarterror';

    setState(() {
      _cameraUnavailable = true;
      if (isNotFound) {
        _cameraNotice = 'No camera was detected on this device. Connect or enable a camera, then tap Retry Camera.';
      } else if (isInUse) {
        _cameraNotice = 'The camera is currently in use by another app or browser tab. Close it and tap Retry Camera.';
      } else {
        _cameraNotice =
            'Camera could not be started${code != null && code.isNotEmpty ? ' ($code)' : ''}. You can retry below or record supervised measurements.';
      }
    });
  }

  Future<void> _initCamera({CameraDescription? preferredCamera}) async {
    if (_isInitializingCamera) return;

    _positioningCountdownTimer?.cancel();
    _positioningCountdownTimer = null;
    final previousController = _cameraController;
    _cameraController = null;

    setState(() {
      _isInitializingCamera = true;
      _cameraReady = false;
      _insecureContext = false;
      _cameraUnavailable = false;
      _permissionDenied = false;
      _permissionPermanentlyDenied = false;
      _cameraNotice = null;
      _positioningCountdownSeconds = null;
      _positioningPassed = false;
      _detectorStatus = 'Looking for you...';
      _visibilityChecks = const {};
      _detectedAngles = const {};
    });

    if (previousController != null) {
      try {
        await _safeStopStream(previousController);
        await previousController.dispose();
      } catch (error) {
        debugPrint('Previous camera dispose failed: $error');
      }
    }
    if (!mounted) return;

    try {
      if (kIsWeb) {
        // Check secure context before calling getUserMedia so plain HTTP never
        // triggers a misleading camera-permission error.
        if (!_isSecureWebContext()) {
          setState(() {
            _insecureContext = true;
            _cameraNotice =
                'Live camera access is blocked because this page is loaded over an insecure connection (${_currentOriginLabel()}). This is not a camera permission error.';
          });
          return;
        }
      } else {
        final status = await Permission.camera.request();
        if (!mounted) return;
        if (status.isPermanentlyDenied || status.isRestricted) {
          setState(() {
            _permissionDenied = true;
            _permissionPermanentlyDenied = true;
            _cameraNotice = 'Camera permission is disabled for AthletiQ. Open app settings to enable it, then return to AthletiQ or tap Retry Camera Permission.';
          });
          return;
        }
        if (!status.isGranted) {
          setState(() {
            _permissionDenied = true;
            _cameraNotice = 'Camera permission is required for live positioning verification. Tap Retry Camera Permission to allow access.';
          });
          return;
        }
      }

      // On Web, availableCameras() and controller.initialize() trigger the
      // browser's native getUserMedia permission prompt directly (compatible
      // with iPhone Safari and Android browsers).
      final cameras = await availableCameras();
      if (!mounted) return;
      if (cameras.isEmpty) {
        setState(() {
          _cameraUnavailable = true;
          _cameraNotice = 'No camera detected on this device. You can retry below or still record supervised measurements.';
        });
        return;
      }

      final preferredDirection =
          preferredCamera?.lensDirection ??
          (!kIsWeb && defaultTargetPlatform == TargetPlatform.android
              ? CameraLensDirection.front
              : CameraLensDirection.back);
      final selected = cameras.firstWhere(
        (camera) =>
            preferredCamera != null && camera.name == preferredCamera.name,
        orElse: () => cameras.firstWhere(
          (camera) => camera.lensDirection == preferredDirection,
          orElse: () => cameras.first,
        ),
      );
      final controller = CameraController(
        selected,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup:
            !kIsWeb && defaultTargetPlatform == TargetPlatform.android
            ? ImageFormatGroup.yuv420
            : ImageFormatGroup.bgra8888,
      );
      await controller.initialize();
      if (!mounted) {
        await controller.dispose();
        return;
      }
      setState(() {
        _availableCameras = cameras;
        _selectedCameraName = selected.name;
        _cameraController = controller;
        _cameraReady = true;
      });
      if (_liveTrackingEnabled && !kIsWeb) {
        unawaited(_startImageStreamIfPossible(controller));
      }
    } on CameraException catch (error) {
      debugPrint('CameraException (${error.code}): ${error.description}');
      if (mounted) {
        _handleCameraError(error.code, error.description);
      }
    } catch (error) {
      debugPrint('Camera initialization failed: $error');
      if (mounted) {
        _handleCameraError(null, error.toString());
      }
    } finally {
      if (mounted) {
        setState(() {
          _isInitializingCamera = false;
        });
      }
    }
  }

  Future<void> _switchCamera() async {
    if (_isInitializingCamera ||
        _checkingFrame ||
        _positioningCountdownSeconds != null ||
        _isAnalyzing ||
        _availableCameras.length < 2 ||
        _cameraController?.value.isRecordingVideo == true) {
      return;
    }

    final currentIndex = _availableCameras.indexWhere(
      (camera) => camera.name == _selectedCameraName,
    );
    final nextIndex = currentIndex < 0
        ? 0
        : (currentIndex + 1) % _availableCameras.length;
    await _initCamera(preferredCamera: _availableCameras[nextIndex]);
  }

  Future<void> _safeStopStream(CameraController controller) async {
    if (!controller.value.isStreamingImages) {
      _isStreamingFrames = false;
      return;
    }
    try {
      await controller.stopImageStream();
    } catch (error) {
      debugPrint('stopImageStream skipped: $error');
    } finally {
      _isStreamingFrames = false;
    }
  }

  Future<void> _startImageStreamIfPossible(CameraController controller) async {
    if (kIsWeb ||
        !_liveTrackingEnabled ||
        !controller.value.isInitialized ||
        controller.value.isRecordingVideo ||
        controller.value.isStreamingImages) {
      return;
    }
    try {
      await controller.startImageStream((CameraImage image) {
        _onCameraStreamImage(controller, image);
      });
      if (mounted) setState(() => _isStreamingFrames = true);
    } catch (error) {
      debugPrint('Live camera stream unavailable: $error');
      if (mounted) setState(() => _isStreamingFrames = false);
    }
  }

  void _onCameraStreamImage(CameraController controller, CameraImage image) {
    if (!_liveTrackingEnabled ||
        _liveRequestInFlight ||
        _checkingFrame ||
        _positioningCountdownSeconds != null ||
        _isAnalyzing ||
        controller.value.isRecordingVideo) {
      return;
    }

    final now = DateTime.now();
    // On Android, run real on-device MediaPipe BlazePose at ~8-12 FPS smoothly.
    if (_service.supportsOnDevicePose &&
        image.format.group == ImageFormatGroup.yuv420 &&
        image.planes.length >= 3) {
      final minGapMs = _isRecordingPoseSequence ? 55 : 95;
      if (now.difference(_lastStreamFrameSent).inMilliseconds < minGapMs) {
        return;
      }
      _lastStreamFrameSent = now;
      _liveRequestInFlight = true;
      unawaited(_processOnDeviceFrame(controller, image));
      return;
    }

    if (now.difference(_lastStreamFrameSent).inMilliseconds < 450) {
      return;
    }
    if (_consecutiveBackendErrors >= 3) {
      return;
    }
    _lastStreamFrameSent = now;
    _liveRequestInFlight = true;
    final sensorOrientation = controller.description.sensorOrientation;
    final bmpBase64 = _encodeCameraImageToBmpBase64(image, sensorOrientation);
    if (bmpBase64 == null) {
      _liveRequestInFlight = false;
      return;
    }
    unawaited(_verifyLiveFrameBase64(bmpBase64, isManualCheck: false));
  }

  Future<void> _processOnDeviceFrame(
    CameraController controller,
    CameraImage image,
  ) async {
    try {
      final yPlane = image.planes[0];
      final uPlane = image.planes[1];
      final vPlane = image.planes[2];
      final res = await _service.detectPoseAndroidFrame(
        y: Uint8List.fromList(yPlane.bytes),
        u: Uint8List.fromList(uPlane.bytes),
        v: Uint8List.fromList(vPlane.bytes),
        width: image.width,
        height: image.height,
        yRowStride: yPlane.bytesPerRow,
        uvRowStride: uPlane.bytesPerRow,
        uvPixelStride: uPlane.bytesPerPixel ?? 1,
        rotationDegrees: controller.description.sensorOrientation,
      );
      if (!mounted || res == null) return;
      _applyOnDeviceDetection(res, isManualCheck: false);
    } catch (error) {
      debugPrint('On-device BlazePose frame failed: $error');
    } finally {
      _liveRequestInFlight = false;
    }
  }

  void _applyOnDeviceDetection(
    Map<String, dynamic> raw, {
    required bool isManualCheck,
  }) {
    final parsedLandmarks = <String, Map<String, double>>{};
    final rawLandmarks = raw['landmarks'];
    if (rawLandmarks is Map) {
      for (final entry in rawLandmarks.entries) {
        final v = entry.value;
        if (v is Map) {
          parsedLandmarks[entry.key.toString()] = {
            'x': (v['x'] as num?)?.toDouble() ?? -1.0,
            'y': (v['y'] as num?)?.toDouble() ?? -1.0,
            'z': (v['z'] as num?)?.toDouble() ?? 0.0,
            'visibility': (v['visibility'] as num?)?.toDouble() ?? 0.0,
          };
        }
      }
    }
    final rawQuality = raw['frame_quality'];
    final frameQuality = rawQuality is Map
        ? Map<String, dynamic>.from(rawQuality)
        : <String, dynamic>{'ok': true, 'issues': const <String>[]};

    var shouldAutoCompleteVerticalJump = false;
    if (_isRecordingPoseSequence &&
        _recordedObservations.length < 1800 &&
        _poseSequenceClock.isRunning) {
      final timestampMs = _poseSequenceClock.elapsedMilliseconds;
      _recordedObservations.add({
        'timestamp_ms': timestampMs.toDouble(),
        'landmarks': parsedLandmarks,
        'frame_quality': frameQuality,
      });
      _recordedFramesCount = _recordedObservations.length;
      if (widget.spec.id == 'vertical_jump' && !_autoCompletionTriggered) {
        shouldAutoCompleteVerticalJump = _verticalJumpLandingDetector.addFrame(
          parsedLandmarks,
          timestampMs,
          frameValid: frameQuality['ok'] != false,
        );
        if (shouldAutoCompleteVerticalJump) {
          _autoCompletionTriggered = true;
          _poseSequenceClock.stop();
        }
      }
    }

    // Smooth landmark coordinates via EMA to eliminate skeleton jitter.
    final smoothed = _smoothLandmarks(parsedLandmarks);
    final local = _analyzeLandmarksLocally(smoothed, frameQuality);
    final frameHasAthlete = _hasReliableAthlete(parsedLandmarks);
    final framePassed = local['positioning_passed'] == true;
    final rawCorrections = List<Map<String, String>>.from(
      local['posture_corrections'] as List,
    );
    final rawGuidance = List<String>.from(local['guidance'] as List);

    // Update hysteresis counters before transitioning visible UI state.
    var nextPhase = _detectionPhase;
    if (frameHasAthlete) {
      _consecutivePresentFrames++;
      _consecutiveMissingFrames = 0;
    } else {
      _consecutiveMissingFrames++;
      _consecutivePresentFrames = 0;
    }

    if (_detectionPhase == _DetectionPhase.searching) {
      if (_consecutivePresentFrames >= _framesToConfirmAthlete ||
          isManualCheck) {
        nextPhase = framePassed
            ? _DetectionPhase.stabilizing
            : _DetectionPhase.positioning;
        _consecutivePassFrames = framePassed ? 1 : 0;
        _consecutiveFailFrames = framePassed ? 0 : 1;
      }
    } else if (_consecutiveMissingFrames >= _framesToLoseAthlete) {
      nextPhase = _DetectionPhase.searching;
      _consecutivePassFrames = 0;
      _consecutiveFailFrames = 0;
    } else if (framePassed) {
      _consecutivePassFrames++;
      _consecutiveFailFrames = 0;
      if (_consecutivePassFrames >= _framesToVerifyPosition ||
          (isManualCheck && frameHasAthlete)) {
        nextPhase = _DetectionPhase.verified;
      } else {
        nextPhase = _DetectionPhase.stabilizing;
      }
    } else {
      _consecutiveFailFrames++;
      _consecutivePassFrames = 0;
      if (_detectionPhase == _DetectionPhase.verified) {
        if (_consecutiveFailFrames >= _framesToLoseVerification) {
          nextPhase = _DetectionPhase.positioning;
        }
      } else {
        nextPhase = _DetectionPhase.positioning;
      }
    }

    // Select ONE clear step-by-step cue for the current phase.
    final (desiredCue, desiredSeverity) = _pickSingleCue(
      phase: nextPhase,
      guidance: rawGuidance,
      corrections: rawCorrections,
    );

    final now = DateTime.now();
    final phaseChanged = nextPhase != _detectionPhase;
    if (desiredCue == _stableCue) {
      _candidateCue = desiredCue;
      _candidateCueFrames = 0;
    } else if (desiredCue == _candidateCue) {
      _candidateCueFrames++;
    } else {
      _candidateCue = desiredCue;
      _candidateCueFrames = 1;
    }

    final allowImmediateSwitch =
        _stableCue.isEmpty ||
        isManualCheck ||
        (phaseChanged &&
            (nextPhase == _DetectionPhase.verified ||
                nextPhase == _DetectionPhase.searching ||
                nextPhase == _DetectionPhase.stabilizing));
    final cooldownPassed =
        now.difference(_lastCueChangedAt).inMilliseconds >= 1100;
    final shouldUpdateCue =
        allowImmediateSwitch ||
        (_candidateCueFrames >= _framesToSwitchCue && cooldownPassed);

    final verified = nextPhase == _DetectionPhase.verified;
    final cueUpdatedText = shouldUpdateCue ? desiredCue : null;
    final cueUpdatedSeverity = shouldUpdateCue ? desiredSeverity : null;
    setState(() {
      if (isManualCheck) _checkingFrame = false;
      _detectionPhase = nextPhase;
      if (nextPhase == _DetectionPhase.searching) {
        _landmarks = const {};
        _smoothedLandmarks = const {};
        _landmarkCount = 0;
      } else if (parsedLandmarks.isNotEmpty) {
        _smoothedLandmarks = smoothed;
        _landmarks = smoothed;
        _landmarkCount = parsedLandmarks.length;
      }
      _fullBodyVisible = local['full_body_visible'] == true;
      _positioningPassed = verified;
      _detectedAngles = Map<String, dynamic>.from(local['angles'] as Map);
      _visibilityChecks = Map<String, bool>.from(
        local['visibility_checks'] as Map,
      );
      _unreliableLandmarks = List<String>.from(
        local['unreliable_landmarks'] as List,
      );
      _postureCorrections = nextPhase == _DetectionPhase.searching
          ? const []
          : rawCorrections;
      _movementStatus = local['movement_status'] as String;
      if (shouldUpdateCue) {
        _stableCue = desiredCue;
        _stableCueSeverity = desiredSeverity;
        _lastCueChangedAt = now;
      }
      _detectorStatus = switch (nextPhase) {
        _DetectionPhase.searching => 'Looking for you...',
        _DetectionPhase.positioning => 'Adjust Position',
        _DetectionPhase.stabilizing => 'Hold Still...',
        _DetectionPhase.verified => 'Ready to Start',
      };
    });

    // Hands-free auto-start countdown management (keeps camera stream active!).
    if (!_assessmentStarted && _autoStartEnabled && !isManualCheck) {
      if (_autoStartCountdownSeconds != null) {
        final lostCompletely = nextPhase == _DetectionPhase.searching;
        final brokeDuringCountdown =
            lostCompletely ||
            _consecutiveFailFrames >= _autoStartFailGraceFrames;
        if (brokeDuringCountdown) {
          final reasonCue = lostCompletely
              ? 'Step back into view so I can see you.'
              : desiredCue;
          _cancelAutoStartCountdown(pausedByUser: false, reasonCue: reasonCue);
        }
      } else if (!_autoStartPausedByUser &&
          verified &&
          _positioningCountdownSeconds == null &&
          !_checkingFrame) {
        _beginAutoStartCountdown();
      } else if (cueUpdatedText != null &&
          cueUpdatedSeverity != 'ok' &&
          nextPhase == _DetectionPhase.positioning) {
        _speakCue(cueUpdatedText);
      }
      // Note: Do NOT speak "Hold still." during stabilizing when auto-start
      // is enabled, otherwise it overlaps/clips the spoken "Three" countdown!
    }

    // Forward real detected 33 landmarks to FastAPI for server connectivity
    // without letting stale HTTP responses overwrite fresher live UI state.
    final shouldSync =
        isManualCheck ||
        (!_backendSyncInFlight &&
            _consecutiveBackendErrors < 3 &&
            now.difference(_lastBackendSyncSent).inMilliseconds >= 600);
    if (shouldSync) {
      _lastBackendSyncSent = now;
      _backendSyncInFlight = true;
      unawaited(
        _syncLandmarksWithBackend(
          parsedLandmarks,
          frameQuality: frameQuality,
          isManualCheck: isManualCheck,
        ),
      );
    }
    if (shouldAutoCompleteVerticalJump && mounted) {
      unawaited(_submitAndAnalyze());
    }
  }

  bool _hasReliableAthlete(Map<String, Map<String, double>> landmarks) {
    if (landmarks.isEmpty) return false;
    final reliableCount = landmarks.values
        .where((lm) => (lm['visibility'] ?? 0.0) >= 0.5)
        .length;
    return reliableCount >= 6;
  }

  Map<String, Map<String, double>> _smoothLandmarks(
    Map<String, Map<String, double>> fresh,
  ) {
    if (fresh.isEmpty) return _smoothedLandmarks;
    if (_smoothedLandmarks.isEmpty) return fresh;
    final out = <String, Map<String, double>>{};
    for (final entry in fresh.entries) {
      final prev = _smoothedLandmarks[entry.key];
      final cur = entry.value;
      final curVis = cur['visibility'] ?? 0.0;
      if (prev == null || curVis < 0.4) {
        out[entry.key] = cur;
      } else {
        final prevVis = prev['visibility'] ?? 0.0;
        out[entry.key] = {
          'x':
              _landmarkSmoothAlpha * cur['x']! +
              (1.0 - _landmarkSmoothAlpha) * prev['x']!,
          'y':
              _landmarkSmoothAlpha * cur['y']! +
              (1.0 - _landmarkSmoothAlpha) * prev['y']!,
          'z':
              _landmarkSmoothAlpha * cur['z']! +
              (1.0 - _landmarkSmoothAlpha) * prev['z']!,
          'visibility':
              _landmarkSmoothAlpha * curVis +
              (1.0 - _landmarkSmoothAlpha) * prevVis,
        };
      }
    }
    return out;
  }

  String _cameraPlacementHint() {
    switch (widget.spec.id) {
      case 'vertical_jump':
        return 'Place phone 2.5–3.5 m away at waist height so your full body fits.';
      case 'one_rm':
        final ex = widget.exercise?.id;
        if (ex == 'bench_press' ||
            ex == 'biceps_curl' ||
            ex == 'triceps_pushdown') {
          return 'Place phone side-on showing your shoulder, elbow, and wrist clearly.';
        }
        return 'Place phone side-on 2–3 m away showing your hips, knees, and ankles.';
      case 'sit_and_reach':
        return 'Place phone side-on at floor level showing your legs and reaching hands.';
      case 'ruler_drop':
        return 'Place phone close from the side showing your catching hand and the ruler.';
      case 'y_balance':
        return 'Place phone at a front-diagonal view showing your legs and floor Y-grid.';
      case 'wall_toss':
        return 'Place phone to the side showing both hands and the wall 2 m away.';
      default:
        return widget.spec.cameraPlacement;
    }
  }

  String _executionHint() {
    if (widget.spec.liveStartPrompt.isNotEmpty) {
      return widget.spec.liveStartPrompt;
    }
    return 'Follow the steps and tap Calculate when finished.';
  }

  (String, String) _pickSingleCue({
    required _DetectionPhase phase,
    required List<String> guidance,
    required List<Map<String, String>> corrections,
  }) {
    if (_assessmentStarted) {
      final warning = corrections.cast<Map<String, String>?>().firstWhere(
        (c) => c != null && c['severity'] != 'ok',
        orElse: () => null,
      );
      if (warning != null && (warning['message'] ?? '').isNotEmpty) {
        return (warning['message']!, warning['severity'] ?? 'warning');
      }
      return (_executionHint(), 'info');
    }

    switch (phase) {
      case _DetectionPhase.searching:
        return (_cameraPlacementHint(), 'info');
      case _DetectionPhase.stabilizing:
        return ('Hold still—confirming your starting position...', 'ready');
      case _DetectionPhase.verified:
        return (
          _autoStartEnabled && !_autoStartPausedByUser
              ? 'Position verified! Hold still—starting automatically.'
              : 'Position verified. Tap Start when you\'re ready.',
          'ok',
        );
      case _DetectionPhase.positioning:
        final errorCue = corrections.cast<Map<String, String>?>().firstWhere(
          (c) => c != null && c['severity'] == 'error',
          orElse: () => null,
        );
        if (errorCue != null && (errorCue['message'] ?? '').isNotEmpty) {
          return (errorCue['message']!, 'error');
        }
        if (guidance.isNotEmpty) {
          return (guidance.first, 'warning');
        }
        return (_cameraPlacementHint(), 'warning');
    }
  }

  Future<void> _syncLandmarksWithBackend(
    Map<String, Map<String, double>> landmarks, {
    required Map<String, dynamic> frameQuality,
    required bool isManualCheck,
  }) async {
    try {
      await _service.verifyFrame(
        testId: widget.spec.id,
        exerciseId: widget.exercise?.id,
        landmarks: landmarks,
        detector: 'mediapipe_android_blazepose',
        frameQuality: frameQuality,
        returnLandmarks: false,
        requestTimeout: isManualCheck
            ? const Duration(seconds: 12)
            : const Duration(seconds: 4),
      );
      if (!mounted) return;
      _consecutiveBackendErrors = 0;
      if (!_backendConnected) {
        setState(() => _backendConnected = true);
      }
    } on ApiException {
      _consecutiveBackendErrors++;
      if (mounted && _backendConnected) {
        setState(() => _backendConnected = false);
      }
    } catch (_) {
      _consecutiveBackendErrors++;
    } finally {
      _backendSyncInFlight = false;
    }
  }

  void _speakCue(String text, {bool force = false}) {
    if (!_voiceGuidanceEnabled || text.trim().isEmpty) return;
    final clean = text.trim();
    final now = DateTime.now();
    if (!force &&
        clean == _lastSpokenText &&
        now.difference(_lastSpokenAt).inSeconds < 6) {
      return;
    }
    if (!force && now.difference(_lastSpokenAt).inMilliseconds < 1800) {
      return;
    }
    _lastSpokenText = clean;
    _lastSpokenAt = now;
    unawaited(_service.speakGuidance(clean, flush: true));
  }

  /// Utterance-synchronized 3 -> 2 -> 1 -> Go! countdown.
  /// Each spoken number finishes completely before the next number starts,
  /// and recording begins ONLY after "Go!" finishes.
  void _beginAutoStartCountdown() {
    if (_autoStartRunning ||
        _assessmentStarted ||
        _checkingFrame ||
        !_autoStartEnabled) {
      return;
    }
    _autoStartRunning = true;
    final runId = ++_countdownRunId;
    unawaited(_runSynchronizedCountdown(runId));
  }

  Future<void> _runSynchronizedCountdown(int runId) async {
    bool isActive() =>
        mounted &&
        runId == _countdownRunId &&
        !_assessmentStarted &&
        _autoStartEnabled;

    // Stop any previous guidance phrase cleanly before saying "Three".
    await _service.stopGuidanceSpeech();
    await Future<void>.delayed(const Duration(milliseconds: 140));
    if (!isActive()) return;

    const steps = <(int, String)>[(3, 'Three'), (2, 'Two'), (1, 'One')];

    for (final (numVal, spokenWord) in steps) {
      if (!isActive()) return;
      final stepStart = DateTime.now();
      setState(() {
        _autoStartCountdownSeconds = numVal;
        _stableCue = 'Hold still. Starting in $numVal...';
        _stableCueSeverity = 'ok';
        _lastCueChangedAt = stepStart;
      });

      if (_voiceGuidanceEnabled) {
        await _service.speakGuidanceAndWait(spokenWord, flush: false);
      }
      if (!isActive()) return;

      // Ensure each visual digit stays clearly visible for at least 950 ms.
      final elapsedMs = DateTime.now().difference(stepStart).inMilliseconds;
      if (elapsedMs < 950) {
        await Future<void>.delayed(Duration(milliseconds: 950 - elapsedMs));
      }
    }

    if (!isActive()) return;
    setState(() {
      _autoStartCountdownSeconds = null;
      _stableCue = 'Go! Perform one jump and land softly.';
      _stableCueSeverity = 'ok';
      _lastCueChangedAt = DateTime.now();
    });

    if (_voiceGuidanceEnabled) {
      await _service.speakGuidanceAndWait('Go!', flush: false);
    }
    if (!isActive()) return;

    _autoStartRunning = false;
    await _startAssessment();
  }

  void _cancelAutoStartCountdown({
    required bool pausedByUser,
    String? reasonCue,
    bool silent = false,
  }) {
    _countdownRunId++;
    _autoStartRunning = false;
    unawaited(_service.stopGuidanceSpeech());
    if (!mounted) return;
    setState(() {
      _autoStartCountdownSeconds = null;
      if (pausedByUser) _autoStartPausedByUser = true;
      if (reasonCue != null && reasonCue.isNotEmpty) {
        _stableCue = reasonCue;
        _stableCueSeverity = 'warning';
        _lastCueChangedAt = DateTime.now();
      }
    });
    if (!silent) {
      if (pausedByUser) {
        _speakCue('Countdown cancelled.', force: true);
      } else if (reasonCue != null && reasonCue.isNotEmpty) {
        _speakCue('Paused. $reasonCue', force: true);
      }
    }
  }

  Future<void> _probeBackend({bool showFeedback = true}) async {
    final discovered = await _service.discoverBackend();
    if (!mounted) return;
    setState(() {
      _backendConnected = discovered != null;
      if (discovered != null) {
        _consecutiveBackendErrors = 0;
        if (_detectorStatus.contains('unreachable') ||
            _detectorStatus == 'Waiting for camera check') {
          _detectorStatus = 'Backend connected';
        }
      }
    });
    if (showFeedback && mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            discovered != null
                ? 'Connected to backend: $discovered'
                : 'Backend unreachable. Tried ${_service.backendBaseUrl} and USB adb reverse (127.0.0.1:8000).',
          ),
        ),
      );
    }
  }

  Future<void> _showBackendConfigDialog() async {
    final urlCtrl = TextEditingController(text: _service.backendBaseUrl);
    String statusText = _backendConnected
        ? 'Connected to ${_service.backendBaseUrl}'
        : 'Not connected (${_service.backendBaseUrl})';
    bool testing = false;

    await showDialog<void>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setDialogState) => AlertDialog(
          backgroundColor: AppColors.cardNavy,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(18),
            side: const BorderSide(color: AppColors.inputBorder),
          ),
          title: const Text(
            'Backend Server Settings',
            style: TextStyle(color: AppColors.white, fontSize: 17),
          ),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                statusText,
                style: TextStyle(
                  color: _backendConnected
                      ? Colors.greenAccent
                      : Colors.amberAccent,
                  fontSize: 12.5,
                  fontWeight: FontWeight.w600,
                ),
              ),
              const SizedBox(height: 12),
              TextField(
                controller: urlCtrl,
                style: const TextStyle(color: AppColors.white, fontSize: 13.5),
                decoration: InputDecoration(
                  labelText: 'FastAPI Base URL',
                  hintText: 'http://192.168.1.17:8000',
                  hintStyle: const TextStyle(color: AppColors.hintWhite),
                  labelStyle: const TextStyle(color: AppColors.mutedWhite),
                  filled: true,
                  fillColor: AppColors.inputFill,
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(10),
                  ),
                ),
              ),
              const SizedBox(height: 10),
              const Text(
                'USB phone (adb reverse): http://127.0.0.1:8000\nWi-Fi phone: http://<PC-LAN-IP>:8000',
                style: TextStyle(color: AppColors.hintWhite, fontSize: 11.5),
              ),
            ],
          ),
          actions: [
            TextButton(
              onPressed: testing
                  ? null
                  : () async {
                      setDialogState(() {
                        testing = true;
                        statusText = 'Searching for backend...';
                      });
                      final found = await _service.discoverBackend();
                      if (!mounted) return;
                      setState(() {
                        _backendConnected = found != null;
                        if (found != null) _consecutiveBackendErrors = 0;
                      });
                      setDialogState(() {
                        testing = false;
                        if (found != null) {
                          urlCtrl.text = found;
                          statusText = 'Connected: $found';
                        } else {
                          statusText = 'No reachable backend found.';
                        }
                      });
                      if (found != null && _cameraController != null) {
                        unawaited(
                          _startImageStreamIfPossible(_cameraController!),
                        );
                      }
                    },
              child: const Text('Auto-Detect'),
            ),
            ElevatedButton(
              style: ElevatedButton.styleFrom(
                backgroundColor: AppColors.electricBlue,
                foregroundColor: AppColors.white,
              ),
              onPressed: testing
                  ? null
                  : () async {
                      final entered = urlCtrl.text.trim();
                      if (entered.isEmpty) return;
                      setDialogState(() {
                        testing = true;
                        statusText = 'Testing $entered...';
                      });
                      final ok = await _service.checkBackendHealth(
                        candidateUrl: entered,
                      );
                      if (!mounted) return;
                      if (ok) {
                        _service.setBackendBaseUrl(entered);
                        setState(() {
                          _backendConnected = true;
                          _consecutiveBackendErrors = 0;
                        });
                        if (_cameraController != null) {
                          unawaited(
                            _startImageStreamIfPossible(_cameraController!),
                          );
                        }
                        if (ctx.mounted) Navigator.of(ctx).pop();
                      } else {
                        setState(() => _backendConnected = false);
                        setDialogState(() {
                          testing = false;
                          statusText = 'Unreachable: $entered/health';
                        });
                      }
                    },
              child: const Text('Save & Test'),
            ),
          ],
        ),
      ),
    );
    urlCtrl.dispose();
  }

  void _beginPositioningCountdown() {
    if (_checkingFrame || _positioningCountdownTimer?.isActive == true) return;

    final controller = _cameraController;
    if (controller == null || !controller.value.isInitialized) {
      setState(() {
        _detectorStatus = 'Camera unavailable';
      });
      return;
    }

    setState(() {
      _positioningCountdownSeconds = 5;
      _positioningPassed = false;
      _detectorStatus = 'Positioning check starts in 5 seconds';
    });

    _positioningCountdownTimer = Timer.periodic(const Duration(seconds: 1), (
      timer,
    ) {
      if (!mounted) {
        timer.cancel();
        return;
      }

      final seconds = _positioningCountdownSeconds;
      if (seconds == null) {
        timer.cancel();
        return;
      }
      if (seconds == 1) {
        timer.cancel();
        _positioningCountdownTimer = null;
        setState(() {
          _positioningCountdownSeconds = null;
          _detectorStatus = 'Checking Position...';
        });
        unawaited(_checkPositioning());
        return;
      }

      setState(() {
        _positioningCountdownSeconds = seconds - 1;
        _detectorStatus = 'Positioning check starts in ${seconds - 1} seconds';
      });
    });
  }

  void _cancelPositioningCountdown() {
    _positioningCountdownTimer?.cancel();
    _positioningCountdownTimer = null;
    if (!mounted) return;

    setState(() {
      _positioningCountdownSeconds = null;
      _positioningPassed = false;
      _detectorStatus = 'Positioning check cancelled';
    });
  }

  Future<void> _checkPositioning() async {
    if (_checkingFrame) return;
    final controller = _cameraController;
    if (controller == null || !controller.value.isInitialized) {
      setState(() {
        _detectorStatus = 'Camera unavailable';
      });
      return;
    }

    setState(() {
      _checkingFrame = true;
      _detectorStatus = 'Analyzing frame...';
    });

    final wasStreaming = controller.value.isStreamingImages;
    try {
      if (wasStreaming) await _safeStopStream(controller);
      final file = await controller.takePicture();
      final bytes = await file.readAsBytes();
      if (bytes.isEmpty) {
        throw const FormatException('Captured image is empty.');
      }

      if (_service.supportsOnDevicePose) {
        final localDet = await _service.detectPoseAndroidJpeg(bytes);
        if (!mounted) return;
        if (localDet != null) {
          _applyOnDeviceDetection(localDet, isManualCheck: true);
          if (wasStreaming &&
              !controller.value.isRecordingVideo &&
              _liveTrackingEnabled) {
            unawaited(_startImageStreamIfPossible(controller));
          }
          return;
        }
      }

      final base64Image = base64Encode(bytes);
      if (base64Image.isEmpty) {
        throw const FormatException('Captured image encoding is empty.');
      }
      await _verifyLiveFrameBase64(base64Image, isManualCheck: true);
    } catch (error) {
      debugPrint('Positioning camera capture failed: $error');
      if (!mounted) return;
      setState(() {
        _checkingFrame = false;
        _positioningPassed = false;
        _detectorStatus = 'Camera frame capture failed';
      });
    }
    if (wasStreaming &&
        mounted &&
        !controller.value.isRecordingVideo &&
        _liveTrackingEnabled) {
      unawaited(_startImageStreamIfPossible(controller));
    }
  }

  Future<void> _verifyLiveFrameBase64(
    String base64Image, {
    required bool isManualCheck,
  }) async {
    try {
      final result = await _service.verifyFrame(
        testId: widget.spec.id,
        exerciseId: widget.exercise?.id,
        imageBase64: base64Image,
        returnLandmarks: true,
        requestTimeout: isManualCheck
            ? const Duration(seconds: 20)
            : const Duration(seconds: 5),
      );

      if (!mounted) return;
      final passed = result['positioning_passed'] == true;
      final rawVis = result['visibility_checks'];
      final rawFullBodyChecks = result['full_body_checks'];
      final rawAngles = result['angles'];
      final rawLandmarks = result['landmarks'];
      final rawConnections = result['skeleton_connections'];
      final rawUnreliable = result['unreliable_landmarks'];
      final rawCorrections = result['posture_corrections'];

      final visibilityChecks = rawVis is Map
          ? rawVis.map((k, v) => MapEntry(k.toString(), v == true))
          : <String, bool>{};
      if (rawFullBodyChecks is Map) {
        visibilityChecks.addAll(
          rawFullBodyChecks.map((k, v) => MapEntry(k.toString(), v == true)),
        );
      }

      final parsedLandmarks = <String, Map<String, double>>{};
      if (rawLandmarks is Map) {
        for (final entry in rawLandmarks.entries) {
          final v = entry.value;
          if (v is Map) {
            parsedLandmarks[entry.key.toString()] = {
              'x': (v['x'] as num?)?.toDouble() ?? -1.0,
              'y': (v['y'] as num?)?.toDouble() ?? -1.0,
              'z': (v['z'] as num?)?.toDouble() ?? 0.0,
              'visibility': (v['visibility'] as num?)?.toDouble() ?? 0.0,
            };
          }
        }
      }

      final parsedConnections = <List<String>>[];
      if (rawConnections is Iterable) {
        for (final pair in rawConnections) {
          if (pair is Iterable && pair.length >= 2) {
            final items = pair.map((e) => e.toString()).toList();
            parsedConnections.add([items[0], items[1]]);
          }
        }
      }

      final parsedCorrections = <Map<String, String>>[];
      if (rawCorrections is Iterable) {
        for (final c in rawCorrections) {
          if (c is Map) {
            parsedCorrections.add({
              'part': (c['part'] ?? 'posture').toString(),
              'severity': (c['severity'] ?? 'ok').toString(),
              'message': (c['message'] ?? '').toString(),
            });
          }
        }
      }

      final detector = (result['detector'] as String?) ?? 'opencv';
      if (detector == 'runtime_blocked') {
        _consecutiveBackendErrors = 3; // Pause auto-polling to avoid log spam.
      } else {
        _consecutiveBackendErrors = 0;
      }

      setState(() {
        _backendConnected = true;
        if (isManualCheck) _checkingFrame = false;
        _positioningPassed = passed;
        _detectorStatus = switch (detector) {
          'mediapipe_tasks_blazepose' || 'mediapipe_blazepose' =>
            parsedLandmarks.isEmpty
                ? 'No athlete detected'
                : '${parsedLandmarks.length}/33 landmarks tracked',
          'runtime_blocked' => 'MediaPipe blocked by OS policy',
          'model_not_configured' => 'Pose model missing',
          'model_invalid' => 'Pose model invalid',
          _ => detector,
        };
        _visibilityChecks = visibilityChecks;
        _detectedAngles = rawAngles is Map
            ? Map<String, dynamic>.from(rawAngles)
            : const {};
        _landmarks = parsedLandmarks;
        if (parsedConnections.isNotEmpty) {
          _skeletonConnections = parsedConnections;
        }
        _unreliableLandmarks = rawUnreliable is Iterable
            ? rawUnreliable.map((e) => e.toString()).toList()
            : const [];
        _postureCorrections = parsedCorrections;
        _movementStatus = (result['movement_status'] as String?) ?? 'waiting';
        _fullBodyVisible = result['full_body_visible'] == true;
        _landmarkCount =
            (result['landmark_count'] as num?)?.toInt() ??
            parsedLandmarks.length;
      });
    } on ApiException catch (error) {
      debugPrint('Frame verification error: $error');
      if (!mounted) return;
      _consecutiveBackendErrors++;
      setState(() {
        _backendConnected =
            error.kind == ApiFailureKind.http ||
            error.kind == ApiFailureKind.invalidResponse;
        if (isManualCheck) _checkingFrame = false;
        _positioningPassed = false;
        _landmarks = const {};
        _postureCorrections = const [];
        _movementStatus = 'offline';
        _detectorStatus = switch (error.kind) {
          ApiFailureKind.connection => 'Backend unreachable',
          ApiFailureKind.connectionRefused => 'Backend connection refused',
          ApiFailureKind.hostResolution => 'Backend host not found',
          ApiFailureKind.timeout => 'Backend connection timed out',
          ApiFailureKind.http => 'Endpoint error (${error.statusCode})',
          ApiFailureKind.invalidResponse => 'Invalid response',
        };
      });
    } catch (error) {
      debugPrint('Frame verification failed: $error');
      if (!mounted) return;
      _consecutiveBackendErrors++;
      setState(() {
        if (isManualCheck) _checkingFrame = false;
        _positioningPassed = false;
        _detectorStatus = 'Frame verification failed';
      });
    } finally {
      _liveRequestInFlight = false;
    }
  }

  Future<void> _startAssessment() async {
    _countdownRunId++;
    _autoStartRunning = false;
    _autoStartCountdownSeconds = null;
    final controller = _cameraController;
    final usePoseSequence =
        _service.supportsOnDevicePose &&
        const {'y_balance', 'vertical_jump'}.contains(widget.spec.id) &&
        !(_manualOverrideEnabled && !_positioningPassed) &&
        controller != null &&
        controller.value.isInitialized;

    final useVideoRecording =
        ((widget.spec.id == 'ruler_drop' &&
                !(_manualOverrideEnabled && !_positioningPassed)) ||
            (widget.spec.id == 'vertical_jump' && !usePoseSequence)) &&
        controller != null &&
        controller.value.isInitialized &&
        !kIsWeb;

    if (widget.spec.id == 'vertical_jump' &&
        (controller == null || !controller.value.isInitialized)) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'A working camera is required for an AI vertical-jump assessment.',
          ),
        ),
      );
      return;
    }

    if (usePoseSequence) {
      _recordedObservations.clear();
      _recordedFramesCount = 0;
      if (widget.spec.id == 'vertical_jump') {
        _verticalJumpLandingDetector = VerticalJumpLandingDetector();
        _autoCompletionTriggered = false;
      }
      _poseSequenceClock
        ..reset()
        ..start();
      _isRecordingPoseSequence = true;
      _videoRecordingMode = false;
      if (!controller.value.isStreamingImages) {
        await _startImageStreamIfPossible(controller);
      }
    } else if (useVideoRecording) {
      try {
        await _safeStopStream(controller);
        _captureInterrupted = false;
        await controller.startVideoRecording();
        _videoRecordingMode = true;
        _isRecordingPoseSequence = false;
      } catch (error) {
        _videoRecordingMode = false;
        if (widget.spec.id == 'vertical_jump') {
          debugPrint('Vertical Jump video recording could not start: $error');
          if (mounted) {
            ScaffoldMessenger.of(context).showSnackBar(
              const SnackBar(
                content: Text(
                  'Camera recording could not start. Please retry the assessment.',
                ),
              ),
            );
          }
          await _startImageStreamIfPossible(controller);
          return;
        }
        debugPrint('Ruler drop video start skipped: $error');
      }
    } else {
      _videoRecordingMode = false;
      _isRecordingPoseSequence = false;
    }
    if (!mounted) return;
    final startPrompt = _executionHint();
    setState(() {
      _assessmentStarted = true;
      _stableCue = startPrompt;
      _stableCueSeverity = 'info';
      _lastCueChangedAt = DateTime.now();
    });
    if (_voiceGuidanceEnabled && startPrompt.isNotEmpty) {
      unawaited(_service.speakGuidance(startPrompt, flush: false));
    }
    if (widget.spec.id == 'wall_toss') {
      _startWallTossTimer();
    }
  }

  void _startWallTossTimer() {
    _countdownTimer?.cancel();
    setState(() {
      _remainingSeconds = 30;
      _wallTossCount = 0;
    });
    _countdownTimer = Timer.periodic(const Duration(seconds: 1), (timer) {
      if (!mounted) {
        timer.cancel();
        return;
      }
      if (_remainingSeconds <= 1) {
        timer.cancel();
        setState(() {
          _remainingSeconds = 0;
          _stableCue = 'Assessment completed! Tap below to see your result.';
          _stableCueSeverity = 'ok';
        });
        _speakCue('Time is up. Assessment completed.', force: true);
      } else {
        final next = _remainingSeconds - 1;
        setState(() => _remainingSeconds = next);
        if (next == 15) {
          _speakCue('Halfway! Keep going.', force: true);
        } else if (next == 5) {
          _speakCue('Five seconds left.', force: true);
        }
      }
    });
  }

  Future<void> _submitAndAnalyze() async {
    if (_isAnalyzing) return;
    if (widget.spec.id == 'wall_toss' && _remainingSeconds > 0) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'Complete the full 30-second attempt before calculating.',
          ),
        ),
      );
      return;
    }
    final controller = _cameraController;
    final isRecordingVideo =
        controller != null && controller.value.isRecordingVideo;
    final isPoseSequenceVerticalJump =
        widget.spec.id == 'vertical_jump' &&
        _isRecordingPoseSequence &&
        _recordedObservations.isNotEmpty;
    final isAiVerticalJump =
        widget.spec.id == 'vertical_jump' &&
        (isRecordingVideo || isPoseSequenceVerticalJump);
    final isAiRulerDrop = widget.spec.id == 'ruler_drop' && isRecordingVideo;
    if (widget.spec.id != 'wall_toss' &&
        !isAiVerticalJump &&
        !isAiRulerDrop &&
        !(_formKey.currentState?.validate() ?? false)) {
      return;
    }

    setState(() => _isAnalyzing = true);

    try {
      double resultValue;
      String unit = widget.spec.unit;
      bool calibrated = true;
      bool aiAssessment = false;
      String validationStatus = _positioningPassed
          ? 'positioning_verified_supervised_measurements'
          : 'supervised_manual_positioning_confirmed';
      String source = _positioningPassed
          ? 'AI Position Check + Supervised Manual Assessment'
          : 'Supervised Manual Assessment';
      String measurementMethod = 'manual_measurements';
      Map<String, dynamic> metrics = {};
      List<String> feedback = [];
      final assessmentTimestamp = DateTime.now().toUtc().toIso8601String();

      switch (widget.spec.id) {
        case 'vertical_jump':
          if (!isAiVerticalJump) {
            throw const FormatException(
              'No jump recording is available. Retry the assessment before calculating a result.',
            );
          }
          late final Map<String, dynamic> apiRes;
          if (isPoseSequenceVerticalJump) {
            _isRecordingPoseSequence = false;
            _poseSequenceClock.stop();
            final observations = List<Map<String, dynamic>>.from(
              _recordedObservations,
            );
            apiRes = await _service.analyzePoseSequenceRemote(
              testId: 'vertical_jump',
              observations: observations,
            );
          } else {
            final recording = await controller!.stopVideoRecording();
            _videoRecordingMode = false;
            final bytes = await recording.readAsBytes();
            apiRes = await _service.analyzeVerticalJumpVideo(
              videoBytes: bytes,
              fileName: recording.name,
              contentType: recording.mimeType ?? 'video/mp4',
            );
          }
          final rawHeight = apiRes['jump_height_cm'];
          final rawResult = apiRes['result_value'];
          final rawDetails = apiRes['details'];
          final details = rawDetails is Map
              ? Map<String, dynamic>.from(rawDetails)
              : null;
          final rawFlightTime =
              apiRes['flight_time_seconds'] ?? details?['flight_time_seconds'];
          if (rawHeight is! num ||
              rawResult is! num ||
              !rawHeight.isFinite ||
              rawHeight <= 0 ||
              rawResult != rawHeight ||
              apiRes['ai_assessment'] != true ||
              apiRes['unit'] != 'cm' ||
              apiRes['assessment_status'] != 'completed' ||
              details == null ||
              details['detected'] != true ||
              rawFlightTime is! num ||
              !rawFlightTime.isFinite ||
              rawFlightTime <= 0) {
            throw const FormatException(
              'The backend did not return a successfully detected jump with a valid flight time.',
            );
          }
          resultValue = rawHeight.toDouble();
          unit = 'cm';
          calibrated = apiRes['calibrated'] == true;
          source = isPoseSequenceVerticalJump
              ? 'AI Pose Sequence Assessment'
              : 'AI Pose Video Assessment';
          aiAssessment = true;
          measurementMethod = 'mediapipe_pose_flight_time';
          validationStatus =
              details['validation_status'] as String? ??
              'AI movement sequence validated';
          metrics = details;
          metrics.addAll({
            'flight_time_seconds': rawFlightTime,
            'assessment_status': apiRes['assessment_status'],
            'detector': apiRes['detector'],
            'frame_count': apiRes['frame_count'],
            'duration_seconds': apiRes['duration_seconds'],
            'ai_assessment': true,
          });
          feedback = ((apiRes['feedback'] as Iterable?) ?? const [])
              .map((e) => e.toString())
              .toList();

        case 'one_rm':
          final weight = double.parse(_inputA.text.trim());
          final reps = int.parse(_inputB.text.trim());
          if (reps < 1 || reps > 30) {
            throw const FormatException(
              'Repetitions must be between 1 and 30.',
            );
          }
          try {
            final apiRes = await _service.calculate1RMRemote(
              exerciseId: widget.exercise!.id,
              weightKg: weight,
              reps: reps,
            );
            resultValue = (apiRes['estimated_1rm_kg'] as num).toDouble();
            feedback = ((apiRes['feedback'] as Iterable?) ?? const [])
                .map((e) => e.toString())
                .toList();
            source = 'Manual Load/Reps + Epley Estimate';
          } on ApiException catch (error) {
            if (error.statusCode != null) rethrow;
            resultValue = FitnessService.calculateEpley1RMLocal(weight, reps);
            feedback = [
              'Estimated 1RM for ${widget.exercise!.name}: ${resultValue.toStringAsFixed(1)} kg (Epley).',
              if (reps > 10)
                'Epley estimates are most accurate at 10 repetitions or fewer.',
              'The backend was offline; load and repetitions were entered manually.',
            ];
            source = 'Manual Load/Reps + Local Epley (Offline)';
          }
          unit = 'kg';
          measurementMethod = 'manual_load_and_repetition_count';
          metrics = {
            'exercise': widget.exercise!.name,
            'muscle_group': widget.exercise!.muscleGroup,
            'weight_kg': weight,
            'reps': reps,
            'formula': 'Epley: W × (1 + R / 30)',
          };

        case 'sit_and_reach':
          final reachCm = double.parse(_inputA.text.trim());
          try {
            final apiRes = await _service.analyzeSessionRemote({
              'test_id': 'sit_and_reach',
              'sit_and_reach_cm': reachCm,
            });
            resultValue = (apiRes['result_value'] as num).toDouble();
            feedback = ((apiRes['feedback'] as Iterable?) ?? const [])
                .map((e) => e.toString())
                .toList();
          } on ApiException catch (error) {
            if (error.statusCode != null) rethrow;
            resultValue = double.parse(reachCm.toStringAsFixed(1));
            source = 'Manual Measurement (Backend Offline)';
            feedback = [
              'Recorded sit-and-reach device reading: ${resultValue.toStringAsFixed(1)} cm.',
              'The backend was offline; this is a supervised manual measurement.',
            ];
          }
          unit = 'cm';
          measurementMethod = 'manual_calibrated_test_device_reading';
          metrics = {'reach_cm': resultValue, 'heel_reference_cm': 38.0};
          if (feedback.isEmpty) {
            feedback = [
              'Recorded sit-and-reach score: ${resultValue.toStringAsFixed(1)} cm.',
              resultValue < 38.0
                  ? 'Below the 38 cm (15 in) heel-line reference (NSCA 3rd Ed., p. 267).'
                  : 'At or beyond the 38 cm (15 in) heel-line reference (NSCA 3rd Ed., p. 267).',
            ];
          }

        case 'ruler_drop':
          if (isAiRulerDrop) {
            final recording = await controller.stopVideoRecording();
            _videoRecordingMode = false;
            final bytes = await recording.readAsBytes();
            final apiRes = await _service.analyzeRulerDropVideo(
              videoBytes: bytes,
              fileName: recording.name,
              contentType: recording.mimeType ?? 'video/mp4',
            );
            resultValue = (apiRes['result_value'] as num).toDouble();
            unit = (apiRes['unit'] as String?) ?? 'ms';
            calibrated = apiRes['calibrated'] == true;
            source = 'AI OpenCV Ruler Motion Timing';
            aiAssessment = true;
            measurementMethod = 'opencv_video_motion_timing';
            final details = apiRes['details'];
            metrics = details is Map
                ? Map<String, dynamic>.from(details)
                : <String, dynamic>{};
            feedback = ((apiRes['feedback'] as Iterable?) ?? const [])
                .map((e) => e.toString())
                .toList();
          } else {
            final dropCm = double.parse(_inputA.text.trim());
            if (dropCm <= 0 || dropCm > 100) {
              throw const FormatException(
                'Drop distance must be between 0 and 100 cm.',
              );
            }
            try {
              final apiRes = await _service.analyzeSessionRemote({
                'test_id': 'ruler_drop',
                'drop_distance_cm': dropCm,
              });
              resultValue = (apiRes['result_value'] as num).toDouble();
              feedback = ((apiRes['feedback'] as Iterable?) ?? const [])
                  .map((e) => e.toString())
                  .toList();
            } on ApiException catch (error) {
              if (error.statusCode != null) rethrow;
              const g = 9.80665;
              resultValue = double.parse(
                (math.sqrt((2.0 * (dropCm / 100.0)) / g) * 1000.0)
                    .toStringAsFixed(1),
              );
              feedback = [
                'Estimated reaction time: ${resultValue.toStringAsFixed(1)} ms (t = √(2d / g)).',
                'Repeat 3–5 randomized drops for reliable assessment.',
                'The backend was offline; ruler displacement was entered manually.',
              ];
              source = 'Manual Ruler Measurement (Backend Offline)';
            }
            unit = 'ms';
            measurementMethod = 'manual_ruler_drop_displacement_physics';
            metrics = {'drop_distance_cm': dropCm, 'formula': 'sqrt(2d / g)'};
          }

        case 'y_balance':
          final ant = double.parse(_inputA.text.trim());
          final pm = double.parse(_inputB.text.trim());
          final pl = double.parse(_inputC.text.trim());
          final ll = double.parse(_inputD.text.trim());
          if (ll <= 0) {
            throw const FormatException(
              'Limb length must be greater than 0 cm.',
            );
          }
          List<String> postureNotes = const [];
          if (_isRecordingPoseSequence && _recordedObservations.isNotEmpty) {
            try {
              _isRecordingPoseSequence = false;
              _poseSequenceClock.stop();
              final seqRes = await _service.analyzePoseSequenceRemote(
                testId: 'y_balance',
                observations: List<Map<String, dynamic>>.from(
                  _recordedObservations,
                ),
              );
              _recordedObservations.clear();
              final vidFeedback = seqRes['feedback'];
              if (vidFeedback is Iterable) {
                postureNotes = vidFeedback.map((e) => e.toString()).toList();
              }
              final details = seqRes['details'];
              if (details is Map) {
                if (details['max_hip_tilt_deg'] != null) {
                  metrics['max_hip_tilt_deg'] = details['max_hip_tilt_deg'];
                }
                if (details['max_trunk_lean_deg'] != null) {
                  metrics['max_trunk_lean_deg'] = details['max_trunk_lean_deg'];
                }
              }
              aiAssessment = true;
            } catch (error) {
              debugPrint('Y-Balance pose sequence analysis skipped: $error');
            }
          } else if (isRecordingVideo) {
            try {
              final recording = await controller.stopVideoRecording();
              _videoRecordingMode = false;
              final bytes = await recording.readAsBytes();
              final vidRes = await _service.analyzeYBalanceVideo(
                videoBytes: bytes,
                fileName: recording.name,
                contentType: recording.mimeType ?? 'video/mp4',
              );
              final vidFeedback = vidRes['feedback'];
              if (vidFeedback is Iterable) {
                postureNotes = vidFeedback.map((e) => e.toString()).toList();
              }
              final details = vidRes['details'];
              if (details is Map) {
                if (details['max_hip_tilt_deg'] != null) {
                  metrics['max_hip_tilt_deg'] = details['max_hip_tilt_deg'];
                }
                if (details['max_trunk_lean_deg'] != null) {
                  metrics['max_trunk_lean_deg'] = details['max_trunk_lean_deg'];
                }
              }
              aiAssessment = true;
            } catch (error) {
              debugPrint('Y-Balance video posture check skipped: $error');
            }
          }
          try {
            final apiRes = await _service.analyzeSessionRemote({
              'test_id': 'y_balance',
              'anterior_cm': ant,
              'posteromedial_cm': pm,
              'posterolateral_cm': pl,
              'limb_length_cm': ll,
            });
            resultValue = (apiRes['result_value'] as num).toDouble();
            feedback = [
              ...((apiRes['feedback'] as Iterable?) ?? const []).map(
                (e) => e.toString(),
              ),
              ...postureNotes,
            ];
          } on ApiException catch (error) {
            if (error.statusCode != null) rethrow;
            resultValue = double.parse(
              (((ant + pm + pl) / (3.0 * ll)) * 100.0).toStringAsFixed(1),
            );
            source = 'Manual Measurements (Backend Offline)';
            feedback = [
              'Y-Balance composite score: ${resultValue.toStringAsFixed(1)}% LL.',
              'The backend was offline; reach distances and limb length were entered manually.',
              ...postureNotes,
            ];
          }
          unit = '% LL';
          measurementMethod = 'manual_directional_reach_and_limb_length';
          metrics.addAll({
            'anterior_cm': ant,
            'posteromedial_cm': pm,
            'posterolateral_cm': pl,
            'limb_length_cm': ll,
          });
          if (feedback.isEmpty) {
            feedback = [
              'Y-Balance composite score: ${resultValue.toStringAsFixed(1)}% LL.',
              'Test both legs to compare dynamic single-leg symmetry.',
            ];
          }

        case 'wall_toss':
          try {
            final apiRes = await _service.analyzeSessionRemote({
              'test_id': 'wall_toss',
              'manual_catches': _wallTossCount,
              'duration_seconds': 30,
            });
            resultValue = (apiRes['result_value'] as num).toDouble();
            feedback = ((apiRes['feedback'] as Iterable?) ?? const [])
                .map((e) => e.toString())
                .toList();
          } on ApiException catch (error) {
            if (error.statusCode != null) rethrow;
            resultValue = _wallTossCount.toDouble();
            source = 'Manual Catch Count (Backend Offline)';
            feedback = [
              'Recorded $_wallTossCount manually counted alternating catches in 30 seconds.',
              'The backend was offline; catches were not AI-tracked.',
            ];
          }
          unit = 'catches';
          measurementMethod = 'manual_supervised_catch_count';
          metrics = {
            'duration_seconds': 30,
            'alternating_catches': _wallTossCount,
          };
          if (feedback.isEmpty) {
            feedback = [
              'Recorded $_wallTossCount alternating catches in 30 seconds.',
              'Use the same 2 m line and ball type for progress tracking.',
            ];
          }

        default:
          throw const FormatException('Unsupported test type.');
      }

      // Ensure Firestore rules limits are strictly respected (<= 25 metric keys, <= 20 feedback lines, <= 60 source chars).
      if (source.length > 60) {
        source = source.substring(0, 60);
      }
      if (feedback.length > 20) {
        feedback = feedback.sublist(0, 20);
      }
      metrics.addAll({
        'attempt_status': 'completed',
        'validation_status': validationStatus,
        'measurement_method': measurementMethod,
        'ai_assessment': aiAssessment,
        'assessment_timestamp_utc': assessmentTimestamp,
      });
      if (metrics.length > 25) {
        final trimmed = <String, dynamic>{};
        for (final entry in metrics.entries.take(25)) {
          trimmed[entry.key] = entry.value;
        }
        metrics = trimmed;
      }

      if (!mounted) return;
      setState(() => _isAnalyzing = false);
      _speakCue('Assessment completed.', force: true);
      Navigator.of(context).push(
        MaterialPageRoute<void>(
          builder: (_) => FitnessResultScreen(
            uid: widget.uid,
            spec: widget.spec,
            exercise: widget.exercise,
            resultValue: resultValue,
            unit: unit,
            calibrated: calibrated,
            assessmentSource: source,
            feedback: feedback,
            secondaryMetrics: metrics,
          ),
        ),
      );
    } on FormatException catch (e) {
      if (!mounted) return;
      _resetAfterFailedAttempt();
      await _showRetryAssessmentDialog(
        title: 'Recording Needs a Retry',
        message: e.message,
      );
    } on ApiException catch (e) {
      if (!mounted) return;
      _resetAfterFailedAttempt();
      final cleanMsg = e.message.trim().isNotEmpty
          ? e.message.trim()
          : 'We could not verify this jump attempt. Please try again.';
      await _showRetryAssessmentDialog(
        title: e.statusCode == 422
            ? 'Jump Could Not Be Verified'
            : 'Unable to Analyze Attempt',
        message: cleanMsg,
      );
    } catch (error) {
      if (!mounted) return;
      if (widget.spec.id == 'vertical_jump') {
        debugPrint('Vertical Jump analysis failed: $error');
      }
      _resetAfterFailedAttempt();
      await _showRetryAssessmentDialog(
        title: 'Unable to Analyze Attempt',
        message: widget.spec.id == 'vertical_jump'
            ? 'Something interrupted the analysis. Keep one full leg in view and retry.'
            : 'Something interrupted the analysis. Please keep both feet visible and retry.',
      );
    }
  }

  void _resetAfterFailedAttempt() {
    setState(() {
      _isAnalyzing = false;
      _isRecordingPoseSequence = false;
      _poseSequenceClock.stop();
      _recordedObservations.clear();
      _recordedFramesCount = 0;
      if (widget.spec.id == 'vertical_jump') {
        _verticalJumpLandingDetector = VerticalJumpLandingDetector();
        _autoCompletionTriggered = false;
        _assessmentStarted = false;
        _autoStartPausedByUser = false;
        _consecutivePassFrames = 0;
        _consecutiveFailFrames = 0;
        _detectionPhase = _DetectionPhase.positioning;
      }
    });
  }

  Future<void> _showRetryAssessmentDialog({
    required String title,
    required String message,
  }) async {
    _speakCue(message, force: true);
    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: AppColors.cardNavy,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: const BorderSide(color: AppColors.inputBorder),
        ),
        title: Row(
          children: [
            const Icon(
              Icons.refresh_rounded,
              color: Colors.amberAccent,
              size: 22,
            ),
            const SizedBox(width: 8),
            Expanded(
              child: Text(
                title,
                style: const TextStyle(
                  color: AppColors.white,
                  fontSize: 16.5,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          ],
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              message,
              style: const TextStyle(
                color: AppColors.mutedWhite,
                fontSize: 13.5,
                height: 1.4,
              ),
            ),
            const SizedBox(height: 12),
            const Text(
              'Tips:\n• Keep your head and at least one full leg in view.\n• Ensure bright, even lighting and a steady phone.\n• Stand still briefly, jump once, and land cleanly.',
              style: TextStyle(
                color: AppColors.hintWhite,
                fontSize: 12,
                height: 1.45,
              ),
            ),
          ],
        ),
        actions: [
          ElevatedButton.icon(
            style: ElevatedButton.styleFrom(
              backgroundColor: AppColors.electricBlue,
              foregroundColor: AppColors.white,
            ),
            onPressed: () => Navigator.of(ctx).pop(),
            icon: const Icon(Icons.replay_rounded, size: 18),
            label: const Text('Retry Recording'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final canStart =
        _detectionPhase == _DetectionPhase.verified || _manualOverrideEnabled;
    final progressStep = _assessmentStarted
        ? 2
        : (_detectionPhase == _DetectionPhase.verified
              ? 1
              : (_cameraReady ? 1 : 0));

    return Scaffold(
      backgroundColor: AppColors.darkNavy,
      appBar: AppBar(
        backgroundColor: AppColors.darkNavy,
        foregroundColor: AppColors.white,
        elevation: 0,
        title: Text(
          widget.exercise != null
              ? widget.exercise!.name
              : widget.spec.shortName,
        ),
        actions: [
          IconButton(
            tooltip: _voiceGuidanceEnabled
                ? 'Mute voice guidance'
                : 'Enable voice guidance',
            onPressed: () {
              setState(() => _voiceGuidanceEnabled = !_voiceGuidanceEnabled);
              if (!_voiceGuidanceEnabled) {
                unawaited(_service.stopGuidanceSpeech());
              } else {
                _speakCue('Voice guidance on.', force: true);
              }
            },
            icon: Icon(
              _voiceGuidanceEnabled
                  ? Icons.volume_up_rounded
                  : Icons.volume_off_rounded,
            ),
          ),
          IconButton(
            tooltip: 'Backend server settings',
            onPressed: _showBackendConfigDialog,
            icon: Stack(
              clipBehavior: Clip.none,
              children: [
                const Icon(Icons.dns_outlined),
                Positioned(
                  right: -2,
                  top: -2,
                  child: Container(
                    width: 8,
                    height: 8,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: _backendConnected
                          ? Colors.greenAccent
                          : Colors.amberAccent,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
      body: Container(
        decoration: const BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [AppColors.darkNavy, AppColors.navySurface],
          ),
        ),
        child: SafeArea(
          child: ListView(
            padding: const EdgeInsets.fromLTRB(12, 6, 12, 16),
            children: [
              _AssessmentProgressBar(
                activeStep: progressStep,
                verified: _detectionPhase == _DetectionPhase.verified,
                assessmentStarted: _assessmentStarted,
              ),
              const SizedBox(height: 10),
              _buildCameraPanel(),
              const SizedBox(height: 12),
              _buildPositioningPanel(),
              const SizedBox(height: 12),
              if (!_assessmentStarted) ...[
                SizedBox(
                  height: 54,
                  child: ElevatedButton.icon(
                    onPressed: canStart ? _startAssessment : null,
                    style: ElevatedButton.styleFrom(
                      backgroundColor:
                          _detectionPhase == _DetectionPhase.verified
                          ? const Color(0xFF16A34A)
                          : AppColors.electricBlue,
                      disabledBackgroundColor: AppColors.inputBorder.withValues(
                        alpha: 0.45,
                      ),
                      foregroundColor: AppColors.white,
                      elevation: 0,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(16),
                      ),
                    ),
                    icon: Icon(
                      canStart
                          ? Icons.play_arrow_rounded
                          : Icons.hourglass_empty_rounded,
                    ),
                    label: AnimatedSwitcher(
                      duration: const Duration(milliseconds: 220),
                      child: Text(
                        _detectionPhase == _DetectionPhase.verified
                            ? 'Position Verified • Start'
                            : _manualOverrideEnabled
                            ? 'Start Supervised Assessment'
                            : 'Position Yourself to Start',
                        key: ValueKey<String>(
                          'start-$_detectionPhase-$_manualOverrideEnabled',
                        ),
                        style: const TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 8),
                _buildSecondaryDetailsSection(canStart: canStart),
              ] else ...[
                _buildMeasurementForm(),
                const SizedBox(height: 14),
                SizedBox(
                  height: 54,
                  child: ElevatedButton.icon(
                    onPressed: _isAnalyzing ? null : _submitAndAnalyze,
                    style: ElevatedButton.styleFrom(
                      backgroundColor: AppColors.electricBlue,
                      foregroundColor: AppColors.white,
                      elevation: 0,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(16),
                      ),
                    ),
                    icon: _isAnalyzing
                        ? const SizedBox(
                            width: 18,
                            height: 18,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              color: AppColors.white,
                            ),
                          )
                        : const Icon(Icons.analytics_rounded),
                    label: Text(
                      _isAnalyzing
                          ? 'Analyzing Assessment...'
                          : widget.spec.id == 'vertical_jump' &&
                                _isRecordingPoseSequence
                          ? 'Finish & Analyze Jump'
                          : _videoRecordingMode &&
                                widget.spec.id == 'ruler_drop'
                          ? 'Analyze Ruler Drop Video'
                          : 'Calculate & View Summary',
                      style: const TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildCameraPanel() {
    if (_isInitializingCamera) {
      return Container(
        constraints: const BoxConstraints(minHeight: 200),
        padding: const EdgeInsets.all(20),
        decoration: BoxDecoration(
          color: AppColors.cardNavy,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: AppColors.inputBorder),
        ),
        child: const Center(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              CircularProgressIndicator(color: AppColors.electricBlueBright),
              SizedBox(height: 12),
              Text(
                'Starting camera...',
                style: TextStyle(color: AppColors.mutedWhite, fontSize: 13),
              ),
            ],
          ),
        ),
      );
    }

    if (_insecureContext) {
      return Container(
        constraints: const BoxConstraints(minHeight: 220),
        padding: const EdgeInsets.all(20),
        decoration: BoxDecoration(
          color: AppColors.cardNavy,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: Colors.amberAccent.withValues(alpha: 0.6)),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            const Icon(
              Icons.lock_outline_rounded,
              color: Colors.amberAccent,
              size: 40,
            ),
            const SizedBox(height: 10),
            const Text(
              'HTTPS Connection Required',
              textAlign: TextAlign.center,
              style: TextStyle(
                color: AppColors.white,
                fontSize: 15.5,
                fontWeight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              _cameraNotice ??
                  'Live camera access requires a secure HTTPS connection.',
              textAlign: TextAlign.center,
              style: const TextStyle(
                color: AppColors.mutedWhite,
                fontSize: 13,
                height: 1.4,
              ),
            ),
            const SizedBox(height: 12),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: AppColors.inputFill,
                borderRadius: BorderRadius.circular(12),
                border: Border.all(color: AppColors.inputBorder),
              ),
              child: const Text(
                'iPhone Safari and Android browsers block the camera on plain http:// addresses. Open AthletiQ via https:// (or localhost on the same device) to enable live camera verification.',
                style: TextStyle(
                  color: AppColors.mutedWhite,
                  fontSize: 12.5,
                  height: 1.45,
                ),
              ),
            ),
            const SizedBox(height: 14),
            ElevatedButton.icon(
              onPressed: _initCamera,
              icon: const Icon(Icons.refresh_rounded, size: 18),
              style: ElevatedButton.styleFrom(
                backgroundColor: AppColors.electricBlue,
                foregroundColor: AppColors.white,
              ),
              label: const Text('Retry Camera'),
            ),
          ],
        ),
      );
    }

    if (_permissionDenied) {
      return Container(
        constraints: const BoxConstraints(minHeight: 220),
        padding: const EdgeInsets.all(20),
        decoration: BoxDecoration(
          color: AppColors.cardNavy,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: AppColors.inputBorder),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            const Icon(
              Icons.no_photography_outlined,
              color: AppColors.electricBlueBright,
              size: 40,
            ),
            const SizedBox(height: 10),
            Text(
              _permissionPermanentlyDenied
                  ? 'Camera Access Blocked'
                  : 'Camera Permission Needed',
              textAlign: TextAlign.center,
              style: const TextStyle(
                color: AppColors.white,
                fontSize: 15.5,
                fontWeight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              _cameraNotice ?? 'Camera permission required.',
              textAlign: TextAlign.center,
              style: const TextStyle(
                color: AppColors.mutedWhite,
                fontSize: 13,
                height: 1.4,
              ),
            ),
            if (kIsWeb) ...[
              const SizedBox(height: 12),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: AppColors.inputFill,
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: AppColors.inputBorder),
                ),
                child: const Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'How to enable camera on iPhone Safari:',
                      style: TextStyle(
                        color: AppColors.white,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    SizedBox(height: 6),
                    Text(
                      '1. Tap the page menu / "aA" icon in Safari\'s address bar → Website Settings → Camera → Allow.\n'
                      '2. Or open iPhone Settings → Apps → Safari → Camera → Allow.\n'
                      '3. Return to AthletiQ and tap Retry Camera Permission below.',
                      style: TextStyle(
                        color: AppColors.mutedWhite,
                        fontSize: 12.5,
                        height: 1.45,
                      ),
                    ),
                    SizedBox(height: 8),
                    Text(
                      'Android browser: tap the lock/settings icon in the address bar → Permissions / Site settings → Camera → Allow.',
                      style: TextStyle(
                        color: AppColors.mutedWhite,
                        fontSize: 12,
                        height: 1.4,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 14),
              ElevatedButton.icon(
                onPressed: _initCamera,
                icon: const Icon(Icons.refresh_rounded, size: 18),
                style: ElevatedButton.styleFrom(
                  backgroundColor: AppColors.electricBlue,
                  foregroundColor: AppColors.white,
                ),
                label: const Text('Retry Camera Permission'),
              ),
            ] else ...[
              const SizedBox(height: 14),
              Wrap(
                alignment: WrapAlignment.center,
                spacing: 10,
                runSpacing: 8,
                children: [
                  if (_permissionPermanentlyDenied)
                    ElevatedButton.icon(
                      onPressed: _openSettings,
                      icon: const Icon(Icons.settings_outlined, size: 18),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: AppColors.electricBlue,
                        foregroundColor: AppColors.white,
                      ),
                      label: const Text('Open Settings'),
                    ),
                  _permissionPermanentlyDenied
                      ? OutlinedButton.icon(
                          onPressed: _initCamera,
                          icon: const Icon(Icons.refresh_rounded, size: 18),
                          style: OutlinedButton.styleFrom(
                            foregroundColor: AppColors.electricBlueBright,
                            side: const BorderSide(
                              color: AppColors.electricBlueBright,
                            ),
                          ),
                          label: const Text('Retry Camera Permission'),
                        )
                      : ElevatedButton.icon(
                          onPressed: _initCamera,
                          icon: const Icon(Icons.refresh_rounded, size: 18),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: AppColors.electricBlue,
                            foregroundColor: AppColors.white,
                          ),
                          label: const Text('Retry Camera Permission'),
                        ),
                ],
              ),
            ],
          ],
        ),
      );
    }

    if (_cameraUnavailable || !_cameraReady || _cameraController == null) {
      return Container(
        constraints: const BoxConstraints(minHeight: 200),
        padding: const EdgeInsets.all(20),
        decoration: BoxDecoration(
          color: AppColors.cardNavy,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: AppColors.inputBorder),
        ),
        child: Center(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(
                Icons.videocam_off_outlined,
                color: AppColors.electricBlueBright,
                size: 38,
              ),
              const SizedBox(height: 10),
              Text(
                _cameraNotice ?? 'Camera could not be started on this device. You can still record verified measurements below.',
                textAlign: TextAlign.center,
                style: const TextStyle(
                  color: AppColors.mutedWhite,
                  fontSize: 13.5,
                  height: 1.4,
                ),
              ),
              const SizedBox(height: 14),
              ElevatedButton.icon(
                onPressed: _initCamera,
                icon: const Icon(Icons.refresh_rounded, size: 18),
                style: ElevatedButton.styleFrom(
                  backgroundColor: AppColors.electricBlue,
                  foregroundColor: AppColors.white,
                ),
                label: const Text('Retry Camera'),
              ),
            ],
          ),
        ),
      );
    }

    return ClipRRect(
      borderRadius: BorderRadius.circular(20),
      child: Stack(
        alignment: Alignment.bottomCenter,
        children: [
          AspectRatio(
            aspectRatio: 3 / 4.15,
            child: Stack(
              fit: StackFit.expand,
              children: [
                CameraPreview(_cameraController!),
                if (_landmarks.isNotEmpty)
                  CustomPaint(
                    painter: _PoseSkeletonPainter(
                      landmarks: _landmarks,
                      connections: _skeletonConnections,
                      postureCorrections: _postureCorrections,
                      angles: _detectedAngles,
                      mirrorHorizontal:
                          _cameraController!.description.lensDirection ==
                          CameraLensDirection.front,
                    ),
                  ),
                // Single smooth status pill at top-left of preview.
                Positioned(
                  top: 12,
                  left: 12,
                  child: _PreviewStatusPill(
                    phase: _detectionPhase,
                    assessmentStarted: _assessmentStarted,
                    isRecording:
                        _isRecordingPoseSequence || _videoRecordingMode,
                    verifyProgress:
                        (_consecutivePassFrames / _framesToVerifyPosition)
                            .clamp(0.0, 1.0),
                  ),
                ),
              ],
            ),
          ),
          if (_availableCameras.length > 1)
            Positioned(
              top: 10,
              right: 10,
              child: DecoratedBox(
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.62),
                  borderRadius: BorderRadius.circular(24),
                  border: Border.all(
                    color: AppColors.white.withValues(alpha: 0.25),
                  ),
                ),
                child: IconButton(
                  tooltip:
                      _cameraController!.description.lensDirection ==
                          CameraLensDirection.front
                      ? 'Switch to rear camera'
                      : 'Switch to front camera',
                  onPressed:
                      _isInitializingCamera ||
                          _checkingFrame ||
                          _isAnalyzing ||
                          _cameraController!.value.isRecordingVideo
                      ? null
                      : _switchCamera,
                  icon: Icon(
                    _cameraController!.description.lensDirection ==
                            CameraLensDirection.front
                        ? Icons.camera_rear_outlined
                        : Icons.camera_front_outlined,
                    color: AppColors.white,
                  ),
                  visualDensity: VisualDensity.compact,
                ),
              ),
            ),
          if (_autoStartCountdownSeconds != null && !_assessmentStarted)
            PositioningCountdownOverlay(
              seconds: _autoStartCountdownSeconds,
              isChecking: false,
              subtitle: 'Hold still — starting automatically',
              onCancel: () => _cancelAutoStartCountdown(pausedByUser: true),
            )
          else if (_positioningCountdownSeconds != null || _checkingFrame)
            PositioningCountdownOverlay(
              seconds: _positioningCountdownSeconds,
              isChecking: _checkingFrame,
              onCancel: _cancelPositioningCountdown,
            ),
        ],
      ),
    );
  }

  /// Displays ONE calm, clear, smoothly transitioning instruction card at a time.
  Widget _buildPositioningPanel() {
    final cueText = _stableCue.isNotEmpty ? _stableCue : _cameraPlacementHint();
    final (accentColor, iconData, headerLabel) = switch (_assessmentStarted
        ? 'active'
        : _stableCueSeverity) {
      'ok' => (Colors.greenAccent, Icons.check_circle_rounded, 'Ready'),
      'ready' => (
        AppColors.electricBlueBright,
        Icons.center_focus_strong_rounded,
        'Hold Steady',
      ),
      'error' => (
        Colors.redAccent,
        Icons.error_outline_rounded,
        'Action Needed',
      ),
      'warning' => (Colors.amberAccent, Icons.tune_rounded, 'Adjust Position'),
      'active' => (
        AppColors.electricBlueBright,
        Icons.directions_run_rounded,
        'In Progress',
      ),
      _ => (
        AppColors.electricBlueBright,
        Icons.videocam_outlined,
        'Step Setup',
      ),
    };

    return AnimatedContainer(
      duration: const Duration(milliseconds: 280),
      curve: Curves.easeOut,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      decoration: BoxDecoration(
        color: AppColors.cardNavy,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(
          color: accentColor.withValues(alpha: 0.55),
          width: 1.2,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(iconData, color: accentColor, size: 20),
              const SizedBox(width: 8),
              AnimatedSwitcher(
                duration: const Duration(milliseconds: 220),
                child: Text(
                  headerLabel,
                  key: ValueKey<String>(headerLabel),
                  style: TextStyle(
                    color: accentColor,
                    fontSize: 12.5,
                    fontWeight: FontWeight.w800,
                    letterSpacing: 0.5,
                  ),
                ),
              ),
              const Spacer(),
              if (_detectionPhase == _DetectionPhase.stabilizing &&
                  !_assessmentStarted)
                SizedBox(
                  width: 58,
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(6),
                    child: LinearProgressIndicator(
                      value: (_consecutivePassFrames / _framesToVerifyPosition)
                          .clamp(0.0, 1.0),
                      minHeight: 5,
                      backgroundColor: AppColors.inputFill,
                      color: Colors.greenAccent,
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 8),
          AnimatedSwitcher(
            duration: const Duration(milliseconds: 280),
            transitionBuilder: (child, animation) => FadeTransition(
              opacity: animation,
              child: SlideTransition(
                position: Tween<Offset>(
                  begin: const Offset(0, 0.12),
                  end: Offset.zero,
                ).animate(animation),
                child: child,
              ),
            ),
            child: Text(
              cueText,
              key: ValueKey<String>(cueText),
              style: const TextStyle(
                color: AppColors.white,
                fontSize: 14.5,
                fontWeight: FontWeight.w600,
                height: 1.38,
              ),
            ),
          ),
        ],
      ),
    );
  }

  /// Collapsed secondary panel keeping technical diagnostics and manual override
  /// available to coaches without cluttering the athlete's main camera view.
  Widget _buildSecondaryDetailsSection({required bool canStart}) {
    return Container(
      decoration: BoxDecoration(
        color: AppColors.cardNavy.withValues(alpha: 0.72),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: AppColors.inputBorder.withValues(alpha: 0.6)),
      ),
      child: Column(
        children: [
          InkWell(
            onTap: () =>
                setState(() => _showTechnicalDetails = !_showTechnicalDetails),
            borderRadius: BorderRadius.circular(14),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
              child: Row(
                children: [
                  const Icon(
                    Icons.tune_rounded,
                    size: 16,
                    color: AppColors.mutedWhite,
                  ),
                  const SizedBox(width: 8),
                  const Expanded(
                    child: Text(
                      'Coach Options & Details',
                      style: TextStyle(
                        color: AppColors.mutedWhite,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  Icon(
                    _showTechnicalDetails
                        ? Icons.expand_less_rounded
                        : Icons.expand_more_rounded,
                    color: AppColors.mutedWhite,
                    size: 18,
                  ),
                ],
              ),
            ),
          ),
          if (_showTechnicalDetails) ...[
            const Divider(color: AppColors.inputBorder, height: 1),
            Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  if (!canStart)
                    CheckboxListTile(
                      contentPadding: EdgeInsets.zero,
                      dense: true,
                      value: _manualOverrideEnabled,
                      onChanged: (v) =>
                          setState(() => _manualOverrideEnabled = v ?? false),
                      activeColor: AppColors.electricBlue,
                      title: const Text(
                        'Supervised / Manual Verification',
                        style: TextStyle(
                          color: AppColors.white,
                          fontSize: 13,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      subtitle: const Text(
                        'Enable Start manually if a coach confirmed positioning.',
                        style: TextStyle(
                          color: AppColors.hintWhite,
                          fontSize: 11.5,
                        ),
                      ),
                    ),
                  SwitchListTile(
                    contentPadding: EdgeInsets.zero,
                    dense: true,
                    value: _autoStartEnabled,
                    onChanged: (v) {
                      setState(() {
                        _autoStartEnabled = v;
                        _autoStartPausedByUser = false;
                      });
                      if (!v && _autoStartCountdownSeconds != null) {
                        _cancelAutoStartCountdown(
                          pausedByUser: false,
                          silent: true,
                        );
                      }
                    },
                    activeThumbColor: AppColors.electricBlueBright,
                    title: const Text(
                      'Hands-Free Auto-Start (3s)',
                      style: TextStyle(
                        color: AppColors.white,
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    subtitle: const Text(
                      'Automatically starts after 3s once position is verified.',
                      style: TextStyle(
                        color: AppColors.hintWhite,
                        fontSize: 11.5,
                      ),
                    ),
                  ),
                  const SizedBox(height: 6),
                  Wrap(
                    spacing: 6,
                    runSpacing: 6,
                    children: [
                      _StatusPill(
                        label: 'Landmarks: $_landmarkCount/33',
                        ok: _landmarkCount >= 20,
                      ),
                      _StatusPill(
                        label: _isStreamingFrames
                            ? 'Stream: Live'
                            : 'Stream: Idle',
                        ok: _isStreamingFrames,
                      ),
                      _StatusPill(
                        label: _fullBodyVisible
                            ? 'Full Body: Yes'
                            : 'Full Body: No',
                        ok: _fullBodyVisible,
                      ),
                      _StatusPill(
                        label: 'Phase: $_movementStatus',
                        ok: _movementStatus == 'ready',
                      ),
                      if (_isRecordingPoseSequence)
                        _StatusPill(
                          label: 'Frames: $_recordedFramesCount',
                          ok: true,
                        ),
                      _StatusPill(
                        label: _backendConnected
                            ? 'Backend: Online'
                            : 'Backend: Offline',
                        ok: _backendConnected,
                      ),
                    ],
                  ),
                  if (_unreliableLandmarks.isNotEmpty &&
                      _landmarkCount > 0) ...[
                    const SizedBox(height: 6),
                    Text(
                      'Low visibility: ${_unreliableLandmarks.take(5).map((e) => e.replaceAll('_', ' ')).join(', ')}',
                      style: const TextStyle(
                        color: Colors.amberAccent,
                        fontSize: 11,
                      ),
                    ),
                  ],
                  if (_visibilityChecks.isNotEmpty) ...[
                    const SizedBox(height: 6),
                    Text(
                      'Checks: ${_visibilityChecks.entries.where((e) => !e.value).map((e) => e.key.replaceAll('_', ' ')).join(', ')}',
                      style: const TextStyle(
                        color: AppColors.hintWhite,
                        fontSize: 11,
                      ),
                    ),
                  ],
                  if (_detectedAngles.isNotEmpty) ...[
                    const SizedBox(height: 8),
                    Text(
                      _detectedAngles.entries
                          .where(
                            (e) =>
                                e.key.endsWith('_deg') &&
                                !e.key.startsWith('left_') &&
                                !e.key.startsWith('right_'),
                          )
                          .map(
                            (e) =>
                                '${e.key.replaceAll('_deg', '').replaceAll('_', ' ')} ${e.value}°',
                          )
                          .join(' • '),
                      style: const TextStyle(
                        color: AppColors.electricBlueBright,
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      TextButton.icon(
                        onPressed:
                            _checkingFrame ||
                                _positioningCountdownSeconds != null
                            ? null
                            : _beginPositioningCountdown,
                        icon: const Icon(Icons.timer_outlined, size: 16),
                        label: const Text('5s Photo Check'),
                      ),
                      const SizedBox(width: 8),
                      TextButton.icon(
                        onPressed: _showBackendConfigDialog,
                        icon: const Icon(Icons.dns_outlined, size: 16),
                        label: const Text('Server URL'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildMeasurementForm() {
    if (widget.spec.id == 'vertical_jump' &&
        !(_manualOverrideEnabled && !_positioningPassed)) {
      return Container(
        padding: const EdgeInsets.all(18),
        decoration: BoxDecoration(
          color: AppColors.cardNavy,
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: AppColors.electricBlue),
        ),
        child: const Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'AI Vertical Jump Capture',
              style: TextStyle(
                color: AppColors.white,
                fontSize: 15.5,
                fontWeight: FontWeight.w700,
              ),
            ),
            SizedBox(height: 10),
            Text(
              'Stand still for the baseline, perform one vertical jump, then land and stand still. The recorded pose data or video is analyzed for a consistently visible leg, takeoff, flight, landing, frame timestamps, and posture. No reach or jump measurements are entered.',
              style: TextStyle(
                color: AppColors.mutedWhite,
                fontSize: 13,
                height: 1.45,
              ),
            ),
            SizedBox(height: 8),
            Text(
              'If neither leg can be tracked, the pose model is unavailable, or the movement is incomplete, no AI result will be generated.',
              style: TextStyle(
                color: AppColors.mutedWhite,
                fontSize: 12.5,
                height: 1.4,
              ),
            ),
          ],
        ),
      );
    }

    if (widget.spec.id == 'wall_toss') {
      return Container(
        padding: const EdgeInsets.all(20),
        decoration: BoxDecoration(
          color: AppColors.cardNavy,
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: AppColors.electricBlue),
        ),
        child: Column(
          children: [
            Text(
              'Time Remaining: $_remainingSeconds s',
              style: const TextStyle(
                color: AppColors.electricBlueBright,
                fontSize: 18,
                fontWeight: FontWeight.w800,
              ),
            ),
            const SizedBox(height: 12),
            Text(
              '$_wallTossCount',
              style: const TextStyle(
                color: AppColors.white,
                fontSize: 52,
                fontWeight: FontWeight.w800,
              ),
            ),
            const Text(
              'Manually Counted Alternating Catches',
              style: TextStyle(color: AppColors.mutedWhite),
            ),
            const SizedBox(height: 4),
            const Text(
              'Ball trajectory and catches are not AI-tracked in this attempt.',
              textAlign: TextAlign.center,
              style: TextStyle(color: AppColors.mutedWhite, fontSize: 12),
            ),
            const SizedBox(height: 16),
            Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                OutlinedButton.icon(
                  onPressed: _wallTossCount > 0 && _remainingSeconds > 0
                      ? () => setState(() => _wallTossCount--)
                      : null,
                  icon: const Icon(Icons.remove_rounded),
                  label: const Text('Undo'),
                ),
                const SizedBox(width: 12),
                ElevatedButton.icon(
                  onPressed: _remainingSeconds > 0
                      ? () => setState(() => _wallTossCount++)
                      : null,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: AppColors.electricBlue,
                    foregroundColor: AppColors.white,
                  ),
                  icon: const Icon(Icons.add_rounded),
                  label: const Text('Count Catch'),
                ),
              ],
            ),
            const SizedBox(height: 8),
            TextButton(
              onPressed: _startWallTossTimer,
              child: const Text('Restart 30s Timer'),
            ),
          ],
        ),
      );
    }

    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: AppColors.cardNavy,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: AppColors.inputBorder),
      ),
      child: Form(
        key: _formKey,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              widget.spec.id == 'vertical_jump'
                  ? 'Enter Jump Measurements'
                  : 'Enter Your Measurement',
              style: const TextStyle(
                color: AppColors.white,
                fontSize: 15.5,
                fontWeight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              switch (widget.spec.id) {
                'one_rm' => 'Enter the weight you lifted and how many clean reps you completed.',
                'sit_and_reach' => 'Read the cm mark your fingertips reached (38 cm lines up with your heels).',
                'ruler_drop' => 'Enter the cm mark on the ruler where your fingers caught it.',
                'y_balance' => 'Enter each reach distance and your leg length in centimetres.',
                _ => 'Enter the measurements you recorded during this test.',
              },
              style: const TextStyle(
                color: AppColors.mutedWhite,
                fontSize: 13,
                height: 1.4,
              ),
            ),
            const SizedBox(height: 12),
            ...switch (widget.spec.id) {
              'vertical_jump' => [
                _numInput(_inputA, 'Standing Reach (cm)', 'e.g. 220'),
                const SizedBox(height: 12),
                _numInput(_inputB, 'Peak Jump Reach (cm)', 'e.g. 274'),
              ],
              'one_rm' => [
                _numInput(_inputA, 'Weight Lifted (kg)', 'e.g. 60'),
                const SizedBox(height: 12),
                _numInput(
                  _inputB,
                  'Clean Repetitions (1–30)',
                  'e.g. 5',
                  isInteger: true,
                ),
              ],
              'sit_and_reach' => [
                _numInput(
                  _inputA,
                  'Reach Reading (cm, 38 cm = heel line)',
                  'e.g. 42',
                ),
              ],
              'ruler_drop' => [
                _numInput(_inputA, 'Ruler Catch Distance (cm)', 'e.g. 16.5'),
              ],
              'y_balance' => [
                _numInput(_inputA, 'Anterior Reach (cm)', 'e.g. 64'),
                const SizedBox(height: 10),
                _numInput(_inputB, 'Posteromedial Reach (cm)', 'e.g. 92'),
                const SizedBox(height: 10),
                _numInput(_inputC, 'Posterolateral Reach (cm)', 'e.g. 88'),
                const SizedBox(height: 10),
                _numInput(_inputD, 'Stance Limb Length (cm)', 'e.g. 90'),
              ],
              _ => const <Widget>[],
            },
          ],
        ),
      ),
    );
  }

  Widget _numInput(
    TextEditingController controller,
    String label,
    String hint, {
    bool isInteger = false,
  }) {
    return TextFormField(
      controller: controller,
      keyboardType: TextInputType.numberWithOptions(decimal: !isInteger),
      style: const TextStyle(color: AppColors.white),
      validator: (value) {
        final text = value?.trim() ?? '';
        if (text.isEmpty) return 'Required';
        if (isInteger) {
          final parsed = int.tryParse(text);
          if (parsed == null || parsed <= 0) {
            return 'Enter a valid whole number';
          }
        } else {
          final parsed = double.tryParse(text);
          if (parsed == null || parsed < 0) return 'Enter a valid number';
        }
        return null;
      },
      decoration: InputDecoration(
        labelText: label,
        hintText: hint,
        hintStyle: const TextStyle(color: AppColors.hintWhite),
        labelStyle: const TextStyle(color: AppColors.mutedWhite),
        filled: true,
        fillColor: AppColors.inputFill,
        border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
      ),
    );
  }

  /// Converts an Android YUV420 camera frame to a compact, upright 24-bit BGR BMP
  /// in pure Dart (zero shutter sound, zero disk writes, zero extra dependencies).
  String? _encodeCameraImageToBmpBase64(CameraImage image, int sensorRotation) {
    if (image.format.group != ImageFormatGroup.yuv420 ||
        image.planes.length < 3) {
      return null;
    }
    final srcW = image.width;
    final srcH = image.height;
    if (srcW < 4 || srcH < 4) return null;

    final maxSide = math.max(srcW, srcH);
    final step = math.max(1, (maxSide / 280).ceil());
    final dw = srcW ~/ step;
    final dh = srcH ~/ step;
    if (dw < 16 || dh < 16) return null;

    final rotate90 = sensorRotation == 90 || sensorRotation == 270;
    final outW = rotate90 ? dh : dw;
    final outH = rotate90 ? dw : dh;
    final rowStrideBytes = ((outW * 3 + 3) ~/ 4) * 4;
    final pixelDataSize = rowStrideBytes * outH;
    final fileSize = 54 + pixelDataSize;
    final bytes = Uint8List(fileSize);
    final header = ByteData.sublistView(bytes, 0, 54);

    // BMP file header
    bytes[0] = 0x42; // 'B'
    bytes[1] = 0x4D; // 'M'
    header.setUint32(2, fileSize, Endian.little);
    header.setUint32(10, 54, Endian.little);
    // DIB header (BITMAPINFOHEADER, top-down negative height)
    header.setUint32(14, 40, Endian.little);
    header.setInt32(18, outW, Endian.little);
    header.setInt32(22, -outH, Endian.little);
    header.setUint16(26, 1, Endian.little);
    header.setUint16(28, 24, Endian.little);
    header.setUint32(34, pixelDataSize, Endian.little);

    final yPlane = image.planes[0];
    final uPlane = image.planes[1];
    final vPlane = image.planes[2];
    final yRowStride = yPlane.bytesPerRow;
    final uvRowStride = uPlane.bytesPerRow;
    final uvPixelStride = uPlane.bytesPerPixel ?? 1;
    final yBytes = yPlane.bytes;
    final uBytes = uPlane.bytes;
    final vBytes = vPlane.bytes;

    for (var sy = 0; sy < dh; sy++) {
      final iy = sy * step;
      final yRow = iy * yRowStride;
      final uvRow = (iy >> 1) * uvRowStride;
      for (var sx = 0; sx < dw; sx++) {
        final ix = sx * step;
        final yIdx = yRow + ix;
        final uvIdx = uvRow + (ix >> 1) * uvPixelStride;
        if (yIdx >= yBytes.length ||
            uvIdx >= uBytes.length ||
            uvIdx >= vBytes.length) {
          continue;
        }
        final y = yBytes[yIdx] & 0xFF;
        final u = (uBytes[uvIdx] & 0xFF) - 128;
        final v = (vBytes[uvIdx] & 0xFF) - 128;
        final r = (y + ((359 * v) >> 8)).clamp(0, 255);
        final g = (y - ((88 * u + 183 * v) >> 8)).clamp(0, 255);
        final b = (y + ((454 * u) >> 8)).clamp(0, 255);

        final int ox;
        final int oy;
        switch (sensorRotation) {
          case 90:
            ox = dh - 1 - sy;
            oy = sx;
          case 270:
            ox = sy;
            oy = dw - 1 - sx;
          case 180:
            ox = dw - 1 - sx;
            oy = dh - 1 - sy;
          default:
            ox = sx;
            oy = sy;
        }
        final off = 54 + oy * rowStrideBytes + ox * 3;
        bytes[off] = b;
        bytes[off + 1] = g;
        bytes[off + 2] = r;
      }
    }
    return base64Encode(bytes);
  }

  /// Computes real bilateral joint angles, full-body visibility, and reliability-gated
  /// posture feedback locally on-device (mirroring `backend/app/services/fitness_algorithms.py`).
  Map<String, dynamic> _analyzeLandmarksLocally(
    Map<String, Map<String, double>> landmarks,
    Map<String, dynamic> frameQuality,
  ) {
    final issues = (frameQuality['issues'] is Iterable)
        ? (frameQuality['issues'] as Iterable).map((e) => e.toString()).toList()
        : <String>[];
    final qualityOk = frameQuality['ok'] != false && issues.isEmpty;

    const fullBodyKeys = [
      'nose',
      'left_shoulder',
      'right_shoulder',
      'left_hip',
      'right_hip',
      'left_knee',
      'right_knee',
      'left_ankle',
      'right_ankle',
      'left_foot_index',
      'right_foot_index',
    ];
    const coreKeys = [
      'nose',
      'left_shoulder',
      'right_shoulder',
      'left_elbow',
      'right_elbow',
      'left_wrist',
      'right_wrist',
      'left_hip',
      'right_hip',
      'left_knee',
      'right_knee',
      'left_ankle',
      'right_ankle',
      'left_heel',
      'right_heel',
      'left_foot_index',
      'right_foot_index',
    ];

    Map<String, double>? pt(String name, [double minVis = 0.5]) {
      final lm = landmarks[name];
      if (lm == null) return null;
      final vis = lm['visibility'] ?? 0.0;
      final x = lm['x'] ?? -1.0;
      final y = lm['y'] ?? -1.0;
      if (vis < minVis || x < 0.0 || x > 1.0 || y < 0.0 || y > 1.0) {
        return null;
      }
      return lm;
    }

    double angle2d(
      Map<String, double> a,
      Map<String, double> b,
      Map<String, double> c,
    ) {
      final bax = a['x']! - b['x']!;
      final bay = a['y']! - b['y']!;
      final bcx = c['x']! - b['x']!;
      final bcy = c['y']! - b['y']!;
      final mag =
          math.sqrt(bax * bax + bay * bay) * math.sqrt(bcx * bcx + bcy * bcy);
      if (mag == 0.0) return 0.0;
      final cosT = ((bax * bcx + bay * bcy) / mag).clamp(-1.0, 1.0);
      return double.parse(
        (math.acos(cosT) * 180.0 / math.pi).toStringAsFixed(1),
      );
    }

    if (landmarks.isEmpty) {
      return {
        'full_body_visible': false,
        'positioning_passed': false,
        'angles': <String, dynamic>{},
        'visibility_checks': <String, bool>{},
        'unreliable_landmarks': coreKeys,
        'posture_corrections': <Map<String, String>>[],
        'movement_status': 'no_athlete',
        'guidance': [
          ...issues,
          'No athlete detected in frame. Ensure good lighting and step back so your body fits fully inside the frame.',
        ],
      };
    }

    final visChecks = <String, bool>{};
    final visiblePts = <Map<String, double>>[];
    final missing = <String>[];
    for (final name in fullBodyKeys) {
      final p = pt(name);
      visChecks[name] = p != null;
      if (p != null) {
        visiblePts.add(p);
      } else {
        missing.add(name);
      }
    }
    final unreliable = coreKeys.where((k) => pt(k) == null).toList();
    double bodyHeight = 0.0;
    if (visiblePts.isNotEmpty) {
      final ys = visiblePts.map((p) => p['y']!).toList();
      bodyHeight = ys.reduce(math.max) - ys.reduce(math.min);
    }
    final fullBodyVisible =
        missing.isEmpty && bodyHeight >= 0.35 && bodyHeight <= 0.96;

    final angles = <String, dynamic>{};
    for (final side in const ['left', 'right']) {
      final s = pt('${side}_shoulder', 0.55);
      final e = pt('${side}_elbow', 0.55);
      final w = pt('${side}_wrist', 0.55);
      final h = pt('${side}_hip', 0.55);
      final k = pt('${side}_knee', 0.55);
      final a = pt('${side}_ankle', 0.55);
      final f = pt('${side}_foot_index', 0.55);
      if (s != null && e != null && w != null) {
        angles['${side}_elbow_deg'] = angle2d(s, e, w);
      }
      if (h != null && s != null && e != null) {
        angles['${side}_shoulder_deg'] = angle2d(h, s, e);
      }
      if (s != null && h != null && k != null) {
        angles['${side}_hip_deg'] = angle2d(s, h, k);
      }
      if (h != null && k != null && a != null) {
        angles['${side}_knee_deg'] = angle2d(h, k, a);
      }
      if (k != null && a != null && f != null) {
        angles['${side}_ankle_deg'] = angle2d(k, a, f);
      }
    }
    for (final j in const [
      'elbow_deg',
      'shoulder_deg',
      'hip_deg',
      'knee_deg',
      'ankle_deg',
    ]) {
      if (angles.containsKey('right_$j')) {
        angles[j] = angles['right_$j'];
      } else if (angles.containsKey('left_$j')) {
        angles[j] = angles['left_$j'];
      }
    }
    final ls = pt('left_shoulder', 0.6);
    final rs = pt('right_shoulder', 0.6);
    final lh = pt('left_hip', 0.6);
    final rh = pt('right_hip', 0.6);
    if (ls != null && rs != null && lh != null && rh != null) {
      final dx = ((ls['x']! + rs['x']!) - (lh['x']! + rh['x']!)) / 2.0;
      final dy = ((lh['y']! + rh['y']!) - (ls['y']! + rs['y']!)) / 2.0;
      final mag = math.sqrt(dx * dx + dy * dy);
      if (mag > 0) {
        angles['trunk_lean_deg'] = double.parse(
          (math.acos((dy / mag).clamp(-1.0, 1.0)) * 180.0 / math.pi)
              .toStringAsFixed(1),
        );
      }
      angles['hip_tilt_deg'] = double.parse(
        (math.atan2((rh['y']! - lh['y']!).abs(), (rh['x']! - lh['x']!).abs()) *
                180.0 /
                math.pi)
            .toStringAsFixed(1),
      );
    }

    final guidance = <String>[...issues];
    final corrections = <Map<String, String>>[];
    void addCue(String part, String sev, String msg) {
      corrections.add({'part': part, 'severity': sev, 'message': msg});
      if (!guidance.contains(msg)) guidance.add(msg);
    }

    final kneeDeg = angles['knee_deg'] as double?;
    final trunkDeg = angles['trunk_lean_deg'] as double?;
    final hipTiltDeg = angles['hip_tilt_deg'] as double?;

    // Strictly assessment-specific visibility & posture validation rules!
    bool hasAny(List<String> keys, [double minVis = 0.55]) =>
        keys.any((k) => pt(k, minVis) != null);
    bool hasSide(List<String> baseParts, [double minVis = 0.55]) {
      final leftOk = baseParts.every((p) => pt('left_$p', minVis) != null);
      final rightOk = baseParts.every((p) => pt('right_$p', minVis) != null);
      return leftOk || rightOk;
    }

    var testVisibilityPassed = true;
    String? missingHint;

    switch (widget.spec.id) {
      case 'vertical_jump':
        testVisibilityPassed = fullBodyVisible;
        if (missing.isNotEmpty) {
          final feetMissing = missing.any(
            (n) =>
                n == 'left_ankle' ||
                n == 'right_ankle' ||
                n == 'left_foot_index' ||
                n == 'right_foot_index',
          );
          missingHint = feetMissing
              ? 'Step back or tilt phone down so both feet are visible.'
              : 'Step back so your full body from head to feet fits.';
        } else if (bodyHeight < 0.35) {
          missingHint =
              'Move closer so your full body fills more of the frame.';
        } else if (bodyHeight > 0.96) {
          missingHint =
              'Move slightly farther back so head and feet have space.';
        }
      case 'one_rm':
        final ex = widget.exercise?.id;
        final isUpper =
            ex == 'bench_press' ||
            ex == 'biceps_curl' ||
            ex == 'triceps_pushdown';
        if (isUpper) {
          testVisibilityPassed = hasSide(const ['shoulder', 'elbow', 'wrist']);
          if (!testVisibilityPassed) {
            missingHint = 'Angle phone side-on so your shoulder, elbow, and wrist are clear.';
          }
        } else {
          testVisibilityPassed = hasSide(const [
            'shoulder',
            'hip',
            'knee',
            'ankle',
          ]);
          if (!testVisibilityPassed) {
            missingHint =
                'Place phone side-on showing your hip, knee, and ankle.';
          }
        }
      case 'sit_and_reach':
        testVisibilityPassed = hasSide(const [
          'shoulder',
          'hip',
          'knee',
          'ankle',
          'wrist',
        ]);
        if (!testVisibilityPassed) {
          missingHint = 'Show your side profile from shoulders and straight legs to hands.';
        }
      case 'ruler_drop':
        testVisibilityPassed = hasAny(const [
          'left_wrist',
          'right_wrist',
          'left_elbow',
          'right_elbow',
        ]);
        if (!testVisibilityPassed) {
          missingHint =
              'Keep your catching hand and the ruler clearly inside the frame.';
        }
      case 'y_balance':
        testVisibilityPassed =
            pt('left_hip', 0.55) != null &&
            pt('right_hip', 0.55) != null &&
            pt('left_knee', 0.55) != null &&
            pt('right_knee', 0.55) != null &&
            pt('left_ankle', 0.55) != null &&
            pt('right_ankle', 0.55) != null;
        if (!testVisibilityPassed) {
          missingHint =
              'Step back so both hips, knees, and ankles stay visible.';
        }
      case 'wall_toss':
        testVisibilityPassed =
            pt('left_wrist', 0.55) != null && pt('right_wrist', 0.55) != null;
        if (!testVisibilityPassed) {
          missingHint =
              'Step back so both hands stay clearly inside the frame.';
        }
    }

    if (missingHint != null) {
      guidance.add(missingHint);
    }

    // Reliability-gated knee valgus check (only when all 6 landmarks >= 0.65).
    final lk = pt('left_knee', 0.65);
    final rk = pt('right_knee', 0.65);
    final la = pt('left_ankle', 0.65);
    final ra = pt('right_ankle', 0.65);
    if (lh != null &&
        rh != null &&
        lk != null &&
        rk != null &&
        la != null &&
        ra != null &&
        (widget.spec.id == 'vertical_jump' ||
            widget.spec.id == 'y_balance' ||
            (widget.spec.id == 'one_rm' && widget.exercise?.id == 'squat'))) {
      final hipW = (lh['x']! - rh['x']!).abs();
      final ankleW = (la['x']! - ra['x']!).abs();
      final kneeW = (lk['x']! - rk['x']!).abs();
      if (hipW >= 0.06 &&
          ankleW >= 0.04 &&
          kneeW < math.min(hipW, ankleW) * 0.72) {
        addCue(
          'knee',
          'warning',
          'Keep knees aligned over your toes—avoid inward collapse.',
        );
      }
    }

    var posturePassed = qualityOk && testVisibilityPassed;

    if (testVisibilityPassed) {
      if (widget.spec.id == 'vertical_jump') {
        if (kneeDeg != null && kneeDeg < 150) {
          addCue(
            'knee',
            'warning',
            'Stand tall with straight legs before jumping.',
          );
          posturePassed = false;
        } else if (trunkDeg != null && trunkDeg > 22) {
          addCue('back', 'warning', 'Keep your chest tall and back upright.');
        }
      } else if (widget.spec.id == 'y_balance') {
        if (hipTiltDeg != null && hipTiltDeg > 12) {
          addCue('hip', 'warning', 'Keep your pelvis level.');
        } else if (trunkDeg != null && trunkDeg > 25) {
          addCue('back', 'warning', 'Stay upright—avoid leaning sideways.');
        }
      } else if (widget.spec.id == 'one_rm') {
        final ex = widget.exercise?.id;
        if (ex == 'squat' && trunkDeg != null && trunkDeg > 45) {
          addCue(
            'back',
            'warning',
            'Lift your chest to reduce excessive forward lean.',
          );
        } else if (ex == 'biceps_curl' && trunkDeg != null && trunkDeg > 18) {
          addCue('back', 'warning', 'Keep your torso still—avoid swinging.');
        } else if (ex == 'calf_raise' && kneeDeg != null && kneeDeg < 155) {
          addCue('knee', 'warning', 'Keep your knees straight during reps.');
        }
      } else if (widget.spec.id == 'sit_and_reach') {
        if (kneeDeg != null && kneeDeg < 160) {
          addCue('knee', 'error', 'Keep both knees fully straight.');
          posturePassed = false;
        }
      } else if (widget.spec.id == 'ruler_drop') {
        if (trunkDeg != null && trunkDeg > 25) {
          addCue('back', 'warning', 'Sit or stand upright for a steady catch.');
        }
      }
    }

    if (posturePassed && corrections.isEmpty) {
      addCue('posture', 'ok', 'Position verified. Ready to start.');
    }

    final status = posturePassed
        ? 'ready'
        : testVisibilityPassed
        ? 'adjust_posture'
        : 'reposition';

    return {
      'full_body_visible': fullBodyVisible,
      'positioning_passed': posturePassed,
      'angles': angles,
      'visibility_checks': visChecks,
      'unreliable_landmarks': unreliable,
      'posture_corrections': corrections,
      'movement_status': status,
      'guidance': guidance.isEmpty
          ? const ['Position verified. Ready to start.']
          : guidance,
    };
  }
}

class _AssessmentProgressBar extends StatelessWidget {
  const _AssessmentProgressBar({
    required this.activeStep,
    required this.verified,
    required this.assessmentStarted,
  });

  final int activeStep;
  final bool verified;
  final bool assessmentStarted;

  @override
  Widget build(BuildContext context) {
    const labels = ['Setup', 'Position', 'Assess', 'Done'];
    return Row(
      children: [
        for (var i = 0; i < labels.length; i++) ...[
          Expanded(
            child: Column(
              children: [
                AnimatedContainer(
                  duration: const Duration(milliseconds: 260),
                  height: 4,
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(4),
                    color: i < activeStep || (i == 1 && verified)
                        ? Colors.greenAccent
                        : i == activeStep
                        ? AppColors.electricBlueBright
                        : AppColors.inputBorder.withValues(alpha: 0.55),
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  labels[i],
                  style: TextStyle(
                    fontSize: 10.5,
                    fontWeight: i == activeStep
                        ? FontWeight.w700
                        : FontWeight.w500,
                    color: i == activeStep
                        ? AppColors.white
                        : i < activeStep || (i == 1 && verified)
                        ? Colors.greenAccent
                        : AppColors.hintWhite,
                  ),
                ),
              ],
            ),
          ),
          if (i < labels.length - 1) const SizedBox(width: 6),
        ],
      ],
    );
  }
}

class _PreviewStatusPill extends StatelessWidget {
  const _PreviewStatusPill({
    required this.phase,
    required this.assessmentStarted,
    required this.isRecording,
    required this.verifyProgress,
  });

  final _DetectionPhase phase;
  final bool assessmentStarted;
  final bool isRecording;
  final double verifyProgress;

  @override
  Widget build(BuildContext context) {
    final (label, color) = assessmentStarted
        ? (
            isRecording ? 'Recording' : 'In Progress',
            isRecording ? Colors.redAccent : AppColors.electricBlueBright,
          )
        : switch (phase) {
            _DetectionPhase.searching => ('Searching...', Colors.white70),
            _DetectionPhase.positioning => (
              'Adjust Position',
              Colors.amberAccent,
            ),
            _DetectionPhase.stabilizing => (
              'Hold Still...',
              AppColors.electricBlueBright,
            ),
            _DetectionPhase.verified => ('Ready', Colors.greenAccent),
          };

    return AnimatedContainer(
      duration: const Duration(milliseconds: 240),
      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.68),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: color.withValues(alpha: 0.75)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(shape: BoxShape.circle, color: color),
          ),
          const SizedBox(width: 7),
          AnimatedSwitcher(
            duration: const Duration(milliseconds: 200),
            child: Text(
              label,
              key: ValueKey<String>(label),
              style: const TextStyle(
                color: AppColors.white,
                fontSize: 12,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _StatusPill extends StatelessWidget {
  const _StatusPill({required this.label, required this.ok});

  final String label;
  final bool ok;

  @override
  Widget build(BuildContext context) {
    final color = ok ? Colors.greenAccent : Colors.amberAccent;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: color.withValues(alpha: 0.6)),
      ),
      child: Text(
        label,
        style: TextStyle(
          color: color,
          fontSize: 11,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}

/// Renders all 33 MediaPipe BlazePose landmarks and skeleton bones over the camera preview.
class _PoseSkeletonPainter extends CustomPainter {
  const _PoseSkeletonPainter({
    required this.landmarks,
    required this.connections,
    required this.postureCorrections,
    required this.angles,
    required this.mirrorHorizontal,
  });

  final Map<String, Map<String, double>> landmarks;
  final List<List<String>> connections;
  final List<Map<String, String>> postureCorrections;
  final Map<String, dynamic> angles;
  final bool mirrorHorizontal;

  static const List<List<String>> _defaultConnections = [
    ['left_shoulder', 'right_shoulder'],
    ['left_shoulder', 'left_hip'],
    ['right_shoulder', 'right_hip'],
    ['left_hip', 'right_hip'],
    ['left_shoulder', 'left_elbow'],
    ['left_elbow', 'left_wrist'],
    ['right_shoulder', 'right_elbow'],
    ['right_elbow', 'right_wrist'],
    ['left_hip', 'left_knee'],
    ['left_knee', 'left_ankle'],
    ['left_ankle', 'left_heel'],
    ['left_ankle', 'left_foot_index'],
    ['left_heel', 'left_foot_index'],
    ['right_hip', 'right_knee'],
    ['right_knee', 'right_ankle'],
    ['right_ankle', 'right_heel'],
    ['right_ankle', 'right_foot_index'],
    ['right_heel', 'right_foot_index'],
  ];

  Offset? _pointFor(String name, Size size) {
    final lm = landmarks[name];
    if (lm == null) return null;
    final x = lm['x'] ?? -1.0;
    final y = lm['y'] ?? -1.0;
    if (x < 0 || x > 1 || y < 0 || y > 1) return null;
    final mappedX = mirrorHorizontal ? (1.0 - x) : x;
    return Offset(mappedX * size.width, y * size.height);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final flaggedParts = <String, String>{};
    for (final c in postureCorrections) {
      final part = c['part'] ?? '';
      final sev = c['severity'] ?? 'ok';
      if (sev == 'error' || sev == 'warning') {
        flaggedParts[part] = sev;
      }
    }

    final boneList = connections.isNotEmpty ? connections : _defaultConnections;
    for (final pair in boneList) {
      final a = _pointFor(pair[0], size);
      final b = _pointFor(pair[1], size);
      if (a == null || b == null) continue;
      final va = landmarks[pair[0]]?['visibility'] ?? 0.0;
      final vb = landmarks[pair[1]]?['visibility'] ?? 0.0;
      final minVis = math.min(va, vb);
      if (minVis < 0.35) continue;

      final Color lineColor;
      if (_isFlagged(pair[0], flaggedParts, 'error') ||
          _isFlagged(pair[1], flaggedParts, 'error')) {
        lineColor = Colors.redAccent;
      } else if (_isFlagged(pair[0], flaggedParts, 'warning') ||
          _isFlagged(pair[1], flaggedParts, 'warning')) {
        lineColor = Colors.amberAccent;
      } else if (minVis < 0.6) {
        lineColor = Colors.amberAccent.withValues(alpha: 0.7);
      } else {
        lineColor = AppColors.electricBlueBright;
      }

      canvas.drawLine(
        a,
        b,
        Paint()
          ..color = lineColor.withValues(alpha: 0.88)
          ..strokeWidth = 2.6
          ..strokeCap = StrokeCap.round,
      );
    }

    for (final entry in landmarks.entries) {
      final pt = _pointFor(entry.key, size);
      if (pt == null) continue;
      final vis = entry.value['visibility'] ?? 0.0;
      final isError = _isFlagged(entry.key, flaggedParts, 'error');
      final isWarning = _isFlagged(entry.key, flaggedParts, 'warning');
      final Color dotColor = isError
          ? Colors.redAccent
          : isWarning
          ? Colors.amberAccent
          : vis >= 0.65
          ? Colors.greenAccent
          : vis >= 0.45
          ? Colors.amberAccent
          : Colors.white54;

      canvas.drawCircle(
        pt,
        vis >= 0.65 ? 4.2 : 3.2,
        Paint()
          ..color = dotColor
          ..style = vis >= 0.45 ? PaintingStyle.fill : PaintingStyle.stroke
          ..strokeWidth = 1.5,
      );
    }
  }

  bool _isFlagged(String landmark, Map<String, String> flagged, String sev) {
    for (final entry in flagged.entries) {
      if (entry.value == sev &&
          entry.key.isNotEmpty &&
          landmark.contains(entry.key)) {
        return true;
      }
    }
    return false;
  }

  @override
  bool shouldRepaint(covariant _PoseSkeletonPainter oldDelegate) {
    return oldDelegate.landmarks != landmarks ||
        oldDelegate.mirrorHorizontal != mirrorHorizontal ||
        oldDelegate.postureCorrections != postureCorrections;
  }
}
