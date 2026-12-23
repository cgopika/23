"""Computer Vision processing using OpenCV and optional MediaPipe BlazePose.

Honesty policy:
- Never fabricates pose landmarks, ruler drops, or ball catches.
- Explicitly reports when MediaPipe or model weights are unavailable.
- Performs real OpenCV lighting/blur checks and motion/contour tracking when cv2 is installed.
"""

import base64
import logging
import os
import tempfile
import threading
from typing import Any, Optional

import numpy as np

from app.core.config import get_settings

logger = logging.getLogger(__name__)

try:
    import cv2  # type: ignore

    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    cv2 = None
    CV2_AVAILABLE = False

try:
    import mediapipe as mp  # type: ignore

    MEDIAPIPE_AVAILABLE = True
except ImportError:  # pragma: no cover
    mp = None
    MEDIAPIPE_AVAILABLE = False

# Full MediaPipe BlazePose 33-point landmark topology (indices 0..32).
_BLAZEPOSE_INDEX_TO_NAME = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

# Standard MediaPipe Pose skeleton connections by landmark name.
BLAZEPOSE_CONNECTIONS: list[list[str]] = [
    # Face
    ["nose", "left_eye_inner"],
    ["left_eye_inner", "left_eye"],
    ["left_eye", "left_eye_outer"],
    ["left_eye_outer", "left_ear"],
    ["nose", "right_eye_inner"],
    ["right_eye_inner", "right_eye"],
    ["right_eye", "right_eye_outer"],
    ["right_eye_outer", "right_ear"],
    ["mouth_left", "mouth_right"],
    # Torso
    ["left_shoulder", "right_shoulder"],
    ["left_shoulder", "left_hip"],
    ["right_shoulder", "right_hip"],
    ["left_hip", "right_hip"],
    # Left arm
    ["left_shoulder", "left_elbow"],
    ["left_elbow", "left_wrist"],
    ["left_wrist", "left_pinky"],
    ["left_wrist", "left_index"],
    ["left_wrist", "left_thumb"],
    ["left_pinky", "left_index"],
    # Right arm
    ["right_shoulder", "right_elbow"],
    ["right_elbow", "right_wrist"],
    ["right_wrist", "right_pinky"],
    ["right_wrist", "right_index"],
    ["right_wrist", "right_thumb"],
    ["right_pinky", "right_index"],
    # Left leg
    ["left_hip", "left_knee"],
    ["left_knee", "left_ankle"],
    ["left_ankle", "left_heel"],
    ["left_ankle", "left_foot_index"],
    ["left_heel", "left_foot_index"],
    # Right leg
    ["right_hip", "right_knee"],
    ["right_knee", "right_ankle"],
    ["right_ankle", "right_heel"],
    ["right_ankle", "right_foot_index"],
    ["right_heel", "right_foot_index"],
]

_FULL_BODY_LANDMARKS = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot_index",
    "right_foot_index",
)

_CORE_TRACKED_LANDMARKS = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

_IMAGE_LANDMARKER_LOCK = threading.Lock()
_IMAGE_LANDMARKER = None
_IMAGE_LANDMARKER_PATH: Optional[str] = None


class PoseModelUnavailableError(ValueError):
    """Raised when the configured Pose Landmarker file is unavailable."""


def _configured_pose_model_path() -> str:
    model_path = get_settings().mediapipe_pose_model_path
    if not model_path.is_file() or model_path.stat().st_size == 0:
        raise PoseModelUnavailableError(
            "Pose Landmarker model is missing or empty. Configure "
            "MEDIAPIPE_POSE_MODEL_PATH or install the bundled model."
        )
    return str(model_path)


def _create_tasks_pose_landmarker(model_path: str, running_mode):
    from mediapipe.tasks import python as mp_python  # type: ignore
    from mediapipe.tasks.python import vision  # type: ignore

    return vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=running_mode,
            min_pose_detection_confidence=0.65,
            min_pose_presence_confidence=0.65,
            min_tracking_confidence=0.65,
        )
    )


def close_pose_landmarker() -> None:
    """Releases the process-wide IMAGE-mode detector during application shutdown."""
    global _IMAGE_LANDMARKER, _IMAGE_LANDMARKER_PATH
    with _IMAGE_LANDMARKER_LOCK:
        if _IMAGE_LANDMARKER is not None:
            _IMAGE_LANDMARKER.close()
            _IMAGE_LANDMARKER = None
            _IMAGE_LANDMARKER_PATH = None


def decode_base64_image(image_base64: str) -> Optional[np.ndarray]:
    """Decodes a base64 JPEG/PNG string into an OpenCV BGR image array."""
    if not CV2_AVAILABLE:
        return None
    raw = image_base64.strip()
    if "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=True)
    except Exception:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def check_frame_quality(frame: np.ndarray) -> dict[str, Any]:
    """Evaluates lighting brightness and focus sharpness using OpenCV."""
    if not CV2_AVAILABLE or frame is None or frame.size == 0:
        return {"ok": False, "brightness": 0.0, "sharpness": 0.0, "issues": ["Invalid frame."]}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    issues: list[str] = []
    if brightness < 45.0:
        issues.append("Lighting is too dim. Move to a brighter area.")
    elif brightness > 225.0:
        issues.append("Image is overexposed. Avoid pointing directly at a bright light.")
    if sharpness < 25.0:
        issues.append("Image appears blurry. Hold the camera steady.")
    return {
        "ok": len(issues) == 0,
        "brightness": round(brightness, 1),
        "sharpness": round(sharpness, 1),
        "issues": issues,
    }


def identify_unreliable_landmarks(
    landmarks: dict[str, dict[str, float]],
    min_visibility: float = 0.5,
) -> list[str]:
    """Returns core landmark names that are missing, out-of-frame, or low-confidence."""
    if not landmarks:
        return list(_CORE_TRACKED_LANDMARKS)
    unreliable: list[str] = []
    for name in _CORE_TRACKED_LANDMARKS:
        lm = landmarks.get(name)
        if not lm:
            unreliable.append(name)
            continue
        vis = float(lm.get("visibility", 0.0))
        x = float(lm.get("x", -1.0))
        y = float(lm.get("y", -1.0))
        if vis < min_visibility or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            unreliable.append(name)
    return unreliable


def validate_full_body_visibility(
    landmarks: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Checks head-to-feet visibility, edge clipping, and camera distance from Pose."""
    checks: dict[str, bool] = {}
    visible_points: list[tuple[float, float]] = []
    for name in _FULL_BODY_LANDMARKS:
        landmark = landmarks.get(name)
        visible = bool(
            landmark
            and float(landmark.get("visibility", 0.0)) >= 0.5
            and 0.0 <= float(landmark.get("x", -1.0)) <= 1.0
            and 0.0 <= float(landmark.get("y", -1.0)) <= 1.0
        )
        checks[name] = visible
        if visible and landmark is not None:
            visible_points.append(
                (float(landmark["x"]), float(landmark["y"]))
            )

    missing = [name for name, visible in checks.items() if not visible]
    unreliable = identify_unreliable_landmarks(landmarks, min_visibility=0.5)

    body_height = (
        max(point[1] for point in visible_points)
        - min(point[1] for point in visible_points)
        if visible_points
        else 0.0
    )
    min_x = min(point[0] for point in visible_points) if visible_points else 0.0
    max_x = max(point[0] for point in visible_points) if visible_points else 0.0
    min_y = min(point[1] for point in visible_points) if visible_points else 0.0
    max_y = max(point[1] for point in visible_points) if visible_points else 0.0

    distance_ok = not missing and 0.35 <= body_height <= 0.96
    guidance: list[str] = []
    if not landmarks:
        return {
            "visible": False,
            "visibility_checks": checks,
            "missing_landmarks": missing,
            "unreliable_landmarks": unreliable,
            "body_height_fraction": 0.0,
            "bounding_box": None,
            "guidance": [],
        }

    if missing:
        feet_missing = any(
            name in missing
            for name in ("left_ankle", "right_ankle", "left_foot_index", "right_foot_index")
        )
        head_missing = "nose" in missing
        if head_missing and feet_missing:
            guidance.append(
                "Step back so your full body from head to feet is visible inside the frame."
            )
        elif feet_missing:
            guidance.append(
                "Tilt the camera down or step back so both ankles and feet are visible."
            )
        elif head_missing:
            guidance.append(
                "Tilt the camera up or step back so your head is clearly inside the frame."
            )
        else:
            guidance.append(
                "Move the camera back and keep your head, both shoulders, hips, knees, ankles, and feet inside the frame."
            )
    if not missing and body_height < 0.35:
        guidance.append(
            "Move closer so your full body occupies more of the camera frame while keeping your head and feet visible."
        )
    elif not missing and body_height > 0.96:
        guidance.append(
            "Move slightly farther from the camera so your head and feet stay comfortably inside the frame."
        )
    if visible_points:
        if min_x < 0.03:
            guidance.append("Shift slightly right (away from the left frame edge).")
        elif max_x > 0.97:
            guidance.append("Shift slightly left (away from the right frame edge).")
        if min_y < 0.02 and "nose" not in missing:
            guidance.append("Leave a little headroom above your head.")
        if max_y > 0.98 and not any(
            n in missing for n in ("left_foot_index", "right_foot_index")
        ):
            guidance.append("Step back slightly so your feet have space at the bottom.")

    bbox = (
        {
            "min_x": round(min_x, 4),
            "min_y": round(min_y, 4),
            "max_x": round(max_x, 4),
            "max_y": round(max_y, 4),
        }
        if visible_points
        else None
    )

    return {
        "visible": not missing and distance_ok,
        "visibility_checks": checks,
        "missing_landmarks": missing,
        "unreliable_landmarks": unreliable,
        "body_height_fraction": round(body_height, 3),
        "bounding_box": bbox,
        "guidance": guidance,
    }


def detect_blazepose_landmarks(frame: np.ndarray) -> dict[str, Any]:
    """Runs MediaPipe BlazePose if available and configured.

    Supports both legacy `mp.solutions.pose` and MediaPipe Tasks when
    `MEDIAPIPE_POSE_MODEL_PATH` points to a `.task` bundle.
    """
    global _IMAGE_LANDMARKER, _IMAGE_LANDMARKER_PATH
    if not CV2_AVAILABLE:
        return {
            "detector": "unavailable",
            "landmarks": {},
            "message": "OpenCV is not installed on the backend server.",
        }
    if not MEDIAPIPE_AVAILABLE:
        return {
            "detector": "unavailable",
            "landmarks": {},
            "message": (
                "MediaPipe is not installed on the backend server. "
                "Install `mediapipe` and configure `MEDIAPIPE_POSE_MODEL_PATH` to enable BlazePose detection."
            ),
        }

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Legacy solutions API (mediapipe <= 0.10.x).
    solutions = getattr(mp, "solutions", None)
    if solutions is not None and hasattr(solutions, "pose"):
        try:
            with _IMAGE_LANDMARKER_LOCK:
                if (
                    _IMAGE_LANDMARKER is None
                    or _IMAGE_LANDMARKER_PATH != "legacy:pose"
                ):
                    if _IMAGE_LANDMARKER is not None:
                        _IMAGE_LANDMARKER.close()
                        _IMAGE_LANDMARKER = None
                        _IMAGE_LANDMARKER_PATH = None
                    _IMAGE_LANDMARKER = solutions.pose.Pose(
                        static_image_mode=True,
                        model_complexity=1,
                        min_detection_confidence=0.5,
                    )
                    _IMAGE_LANDMARKER_PATH = "legacy:pose"
                result = _IMAGE_LANDMARKER.process(rgb)
        except Exception:
            logger.exception("MediaPipe legacy Pose initialization or inference failed")
            return {
                "detector": "model_invalid",
                "landmarks": {},
                "message": (
                    "Pose Landmarker could not be initialized. Verify that the configured "
                    "MediaPipe model and runtime are valid."
                ),
            }
        if not result.pose_landmarks:
            return {"detector": "mediapipe_blazepose", "landmarks": {}, "message": "No athlete detected."}
        landmarks: dict[str, dict[str, float]] = {}
        for idx, name in _BLAZEPOSE_INDEX_TO_NAME.items():
            lm = result.pose_landmarks.landmark[idx]
            landmarks[name] = {
                "x": round(float(lm.x), 4),
                "y": round(float(lm.y), 4),
                "z": round(float(lm.z), 4),
                "visibility": round(float(lm.visibility), 4),
            }
        return {"detector": "mediapipe_blazepose", "landmarks": landmarks, "message": "ok"}

    # MediaPipe Tasks IMAGE detector is reused across positioning frames.
    if hasattr(mp, "tasks"):
        try:
            model_path = _configured_pose_model_path()
            from mediapipe.tasks.python import vision  # type: ignore

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            with _IMAGE_LANDMARKER_LOCK:
                if (
                    _IMAGE_LANDMARKER is None
                    or _IMAGE_LANDMARKER_PATH != model_path
                ):
                    if _IMAGE_LANDMARKER is not None:
                        _IMAGE_LANDMARKER.close()
                        _IMAGE_LANDMARKER = None
                        _IMAGE_LANDMARKER_PATH = None
                    detector = _create_tasks_pose_landmarker(
                        model_path,
                        vision.RunningMode.IMAGE,
                    )
                    _IMAGE_LANDMARKER = detector
                    _IMAGE_LANDMARKER_PATH = model_path
                detection = _IMAGE_LANDMARKER.detect(mp_image)
        except PoseModelUnavailableError as exc:
            return {
                "detector": "model_not_configured",
                "landmarks": {},
                "message": str(exc),
            }
        except OSError as exc:
            logger.exception(
                "MediaPipe native runtime could not be loaded"
            )
            if "Application Control policy" in str(exc) or getattr(exc, "winerror", None) == 4551:
                return {
                    "detector": "runtime_blocked",
                    "landmarks": {},
                    "message": (
                        "MediaPipe native library is blocked by this computer's Windows "
                        "Application Control policy. Run the backend on Linux/WSL/cloud "
                        "or allowlist the Python environment to enable BlazePose tracking."
                    ),
                }
            return {
                "detector": "model_invalid",
                "landmarks": {},
                "message": (
                    "Pose Landmarker could not be initialized. Verify that the configured "
                    "model is a valid MediaPipe Pose Landmarker file."
                ),
            }
        except Exception:
            logger.exception(
                "MediaPipe Pose Landmarker initialization or inference failed"
            )
            return {
                "detector": "model_invalid",
                "landmarks": {},
                "message": (
                    "Pose Landmarker could not be initialized. Verify that the configured "
                    "model is a valid MediaPipe Pose Landmarker file."
                ),
            }
        if not detection.pose_landmarks:
            return {"detector": "mediapipe_tasks_blazepose", "landmarks": {}, "message": "No athlete detected."}
        first = detection.pose_landmarks[0]
        landmarks = {}
        for idx, name in _BLAZEPOSE_INDEX_TO_NAME.items():
            lm = first[idx]
            landmarks[name] = {
                "x": round(float(lm.x), 4),
                "y": round(float(lm.y), 4),
                "z": round(float(lm.z), 4),
                "visibility": round(float(getattr(lm, "visibility", 1.0)), 4),
            }
        return {"detector": "mediapipe_tasks_blazepose", "landmarks": landmarks, "message": "ok"}

    return {
        "detector": "model_not_configured",
        "landmarks": {},
        "message": (
            "Pose Landmarker model is missing or empty. Configure "
            "MEDIAPIPE_POSE_MODEL_PATH or install the bundled model."
        ),
    }


def analyze_pose_video(video_bytes: bytes) -> dict[str, Any]:
    """Runs MediaPipe Pose VIDEO inference on real frames from a recorded clip."""
    if not CV2_AVAILABLE:
        raise ValueError("OpenCV is unavailable; video analysis cannot run.")
    if not video_bytes:
        raise ValueError("The recorded video is empty.")
    if not MEDIAPIPE_AVAILABLE:
        raise ValueError("MediaPipe is unavailable; pose analysis cannot run.")

    legacy_solutions = getattr(mp, "solutions", None)
    legacy_video_mode = (
        legacy_solutions is not None and hasattr(legacy_solutions, "pose")
    )
    if legacy_video_mode:
        model_path = ""
    else:
        model_path = _configured_pose_model_path()

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as video_file:
        video_file.write(video_bytes)
        video_path = video_file.name

    capture = None
    detector = None
    observations: list[dict[str, Any]] = []
    try:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise ValueError("The uploaded video could not be decoded.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps < 8.0 or fps > 120.0:
            raise ValueError("Video frame rate must be between 8 and 120 FPS.")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = frame_count / fps if frame_count > 0 else 0.0
        if duration_seconds < 0.5 or duration_seconds > 60.0:
            raise ValueError("Record a continuous assessment video of 0.5–60 seconds.")

        if legacy_video_mode:
            detector = legacy_solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.65,
                min_tracking_confidence=0.65,
            )

        frame_index = 0
        previous_timestamp_ms: Optional[float] = None
        while True:
            success, frame = capture.read()
            if not success:
                break
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if not np.isfinite(timestamp_ms) or timestamp_ms <= 0:
                timestamp_ms = frame_index * 1000.0 / fps
            if (
                previous_timestamp_ms is not None
                and timestamp_ms <= previous_timestamp_ms
            ):
                timestamp_ms = max(
                    frame_index * 1000.0 / fps,
                    previous_timestamp_ms + 1000.0 / fps,
                )
            previous_timestamp_ms = timestamp_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if legacy_video_mode:
                result = detector.process(rgb)
                pose_landmarks = (
                    result.pose_landmarks.landmark
                    if result.pose_landmarks
                    else None
                )
                detector_name = "mediapipe_pose_legacy_video"
            else:
                from mediapipe.tasks.python import vision  # type: ignore

                if detector is None:
                    try:
                        detector = _create_tasks_pose_landmarker(
                            model_path,
                            vision.RunningMode.VIDEO,
                        )
                    except Exception as exc:
                        logger.exception(
                            "MediaPipe Pose Landmarker video initialization failed"
                        )
                        raise ValueError(
                            "Pose Landmarker model is invalid or could not be initialized."
                        ) from exc
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )
                result = detector.detect_for_video(
                    mp_image, int(timestamp_ms)
                )
                pose_landmarks = (
                    result.pose_landmarks[0] if result.pose_landmarks else None
                )
                detector_name = "mediapipe_pose_tasks_video"

            landmarks: dict[str, dict[str, float]] = {}
            if pose_landmarks is not None:
                for landmark_index, name in _BLAZEPOSE_INDEX_TO_NAME.items():
                    landmark = pose_landmarks[landmark_index]
                    landmarks[name] = {
                        "x": round(float(landmark.x), 5),
                        "y": round(float(landmark.y), 5),
                        "z": round(float(landmark.z), 5),
                        "visibility": round(
                            float(getattr(landmark, "visibility", 1.0)), 4
                        ),
                    }

            observations.append(
                {
                    "timestamp_ms": round(timestamp_ms, 2),
                    "landmarks": landmarks,
                    "frame_quality": check_frame_quality(frame),
                }
            )
            frame_index += 1
            if frame_index > 7200:
                raise ValueError("Video exceeds the 60-second frame limit.")

        if not observations:
            raise ValueError("No readable frames were found in the video.")
        return {
            "detector": detector_name,
            "fps": fps,
            "duration_seconds": round(frame_index / fps, 3),
            "frame_count": frame_index,
            "observations": observations,
        }
    finally:
        if capture is not None:
            capture.release()
        if detector is not None:
            detector.close()
        try:
            os.unlink(video_path)
        except OSError:
            pass


def analyze_ruler_drop_frames(
    frames: list[np.ndarray],
    fps: float,
    motion_threshold: float = 0.015,
) -> dict[str, Any]:
    """Detects ruler release and catch frames via OpenCV frame-to-frame motion."""
    if not CV2_AVAILABLE:
        return {"detected": False, "reason": "OpenCV is not available on the server."}
    if fps <= 0:
        return {"detected": False, "reason": "FPS must be greater than zero."}
    if len(frames) < 4:
        return {
            "detected": False,
            "reason": "At least 4 consecutive frames are required for motion analysis.",
        }

    grays = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0) for f in frames]
    motion_scores: list[float] = []
    for i in range(1, len(grays)):
        diff = cv2.absdiff(grays[i], grays[i - 1])
        _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
        ratio = float(np.count_nonzero(thresh)) / float(thresh.size)
        motion_scores.append(ratio)

    moving_indices = [i + 1 for i, s in enumerate(motion_scores) if s >= motion_threshold]
    if not moving_indices:
        return {
            "detected": False,
            "reason": "No ruler release motion detected. Ensure plain background, ruler visibility, and steady camera.",
        }

    release_frame = moving_indices[0]
    catch_frame = moving_indices[-1]
    if catch_frame <= release_frame:
        return {
            "detected": False,
            "reason": "Could not distinguish separate release and catch frames.",
        }

    reaction_ms = round(((catch_frame - release_frame) / fps) * 1000.0, 1)
    return {
        "detected": True,
        "release_frame": release_frame,
        "catch_frame": catch_frame,
        "fps": fps,
        "reaction_time_ms": reaction_ms,
        "note": f"Detected via OpenCV motion analysis (±{round(500.0 / fps, 1)} ms frame quantization).",
    }


def analyze_ruler_drop_video(
    video_bytes: bytes,
    motion_threshold: float = 0.015,
) -> dict[str, Any]:
    """Extracts video frames and detects ruler drop release & catch timestamps via OpenCV."""
    if not CV2_AVAILABLE:
        raise ValueError("OpenCV is unavailable; ruler-drop video analysis cannot run.")
    if not video_bytes:
        raise ValueError("The recorded video is empty.")

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as video_file:
        video_file.write(video_bytes)
        video_path = video_file.name

    capture = None
    try:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise ValueError("The uploaded video could not be decoded.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps < 8.0 or fps > 240.0:
            raise ValueError("Video frame rate must be between 8 and 240 FPS.")

        frames: list[np.ndarray] = []
        timestamps_ms: list[float] = []
        idx = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            ts = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if not np.isfinite(ts) or ts <= 0:
                ts = idx * 1000.0 / fps
            frames.append(frame)
            timestamps_ms.append(ts)
            idx += 1
            if idx > 1800:
                raise ValueError("Ruler drop video exceeds the maximum allowed length.")

        res = analyze_ruler_drop_frames(frames, fps=fps, motion_threshold=motion_threshold)
        if not res.get("detected"):
            return res

        rel_i = int(res["release_frame"])
        cat_i = int(res["catch_frame"])
        if 0 <= rel_i < len(timestamps_ms) and 0 <= cat_i < len(timestamps_ms):
            dt_ms = round(timestamps_ms[cat_i] - timestamps_ms[rel_i], 1)
            if 60.0 <= dt_ms <= 1200.0:
                res["reaction_time_ms"] = dt_ms
                res["release_timestamp_ms"] = round(timestamps_ms[rel_i], 1)
                res["catch_timestamp_ms"] = round(timestamps_ms[cat_i], 1)
            else:
                return {
                    "detected": False,
                    "reason": (
                        f"Detected motion interval ({dt_ms:.0f} ms) is outside the valid "
                        "60–1200 ms human reaction range. Record against a plain background "
                        "with a steady camera capturing just the drop and catch."
                    ),
                }
        res["frame_count"] = len(frames)
        res["duration_seconds"] = round(len(frames) / fps, 3)
        res["method"] = "opencv_video_motion_timing"
        return res
    finally:
        if capture is not None:
            capture.release()
        try:
            os.unlink(video_path)
        except OSError:
            pass


def analyze_wall_toss_frames(
    frames: list[np.ndarray],
    duration_seconds: float,
) -> dict[str, Any]:
    """Counts alternating left/right hand-zone catches via OpenCV moving-object centroid."""
    if not CV2_AVAILABLE:
        return {"detected": False, "catches": 0, "reason": "OpenCV is not available on the server."}
    if len(frames) < 4:
        return {
            "detected": False,
            "catches": 0,
            "reason": "Insufficient frames to track ball movement and alternating catches.",
        }

    h, w = frames[0].shape[:2]
    midpoint_x = w / 2.0
    grays = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (7, 7), 0) for f in frames]

    last_side: Optional[str] = None
    alternations = 0
    tracked_frames = 0
    for i in range(1, len(grays)):
        diff = cv2.absdiff(grays[i], grays[i - 1])
        _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < (h * w) * 0.0004 or area > (h * w) * 0.25:
            continue
        moments = cv2.moments(largest)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        tracked_frames += 1
        side = "left" if cx < midpoint_x else "right"
        if last_side is not None and side != last_side:
            alternations += 1
        last_side = side

    if tracked_frames < 2:
        return {
            "detected": False,
            "catches": 0,
            "reason": "Ball motion was not clearly visible. Ensure strong contrast between ball and wall.",
        }

    return {
        "detected": True,
        "catches": alternations,
        "tracked_frames": tracked_frames,
        "duration_seconds": duration_seconds,
        "note": "Counted from OpenCV moving-object left/right transitions.",
    }
