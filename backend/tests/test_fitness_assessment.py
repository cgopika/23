import base64
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
import numpy as np

BACKEND_DIR = str(Path(__file__).resolve().parents[1])
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.services.fitness_algorithms import (  # noqa: E402
    analyze_vertical_jump_sequence,
    analyze_y_balance_sequence,
    build_feedback,
    calculate_angle_2d,
    calculate_epley_1rm,
    calculate_joint_angles,
    calculate_ruler_drop_reaction_time,
    calculate_sit_and_reach,
    calculate_vertical_jump_height,
    calculate_y_balance_score,
    evaluate_posture_for_test,
)
from app.services.fitness_knowledge import get_catalog  # noqa: E402
from app.routers.fitness import analyze_assessment_session  # noqa: E402
from app.schemas.fitness import AnalyzeSessionRequest  # noqa: E402
from app.main import app  # noqa: E402
from app.core.config import BACKEND_DIR as BACKEND_ROOT, get_settings  # noqa: E402
from app.services import vision_service  # noqa: E402


class TestFitnessCatalogAndAlgorithms(unittest.TestCase):
    def test_pose_model_default_path_is_backend_relative_and_exists(self):
        get_settings.cache_clear()
        try:
            with patch.dict(os.environ, {"MEDIAPIPE_POSE_MODEL_PATH": ""}):
                model_path = get_settings().mediapipe_pose_model_path
            self.assertEqual(
                model_path,
                BACKEND_ROOT / "models" / "pose_landmarker_lite.task",
            )
            self.assertTrue(model_path.is_file())
            self.assertGreater(model_path.stat().st_size, 0)
        finally:
            get_settings.cache_clear()

    def test_relative_pose_model_override_resolves_from_backend_directory(self):
        get_settings.cache_clear()
        try:
            with patch.dict(
                "os.environ",
                {"MEDIAPIPE_POSE_MODEL_PATH": "models/pose_landmarker_lite.task"},
            ):
                settings = get_settings()
            self.assertEqual(
                settings.mediapipe_pose_model_path,
                BACKEND_ROOT / "models" / "pose_landmarker_lite.task",
            )
        finally:
            get_settings.cache_clear()

    def test_tasks_pose_model_initializes_and_processes_a_frame(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        result = vision_service.detect_blazepose_landmarks(frame)

        self.assertEqual(result["detector"], "mediapipe_tasks_blazepose")
        self.assertIsInstance(result["landmarks"], dict)
        self.assertIn("message", result)

    def test_tasks_video_landmarker_processes_frames_with_monotonic_timestamps(self):
        fps = 8.0
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "pose_video.mp4"
            writer = vision_service.cv2.VideoWriter(
                str(video_path),
                vision_service.cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (320, 240),
            )
            if not writer.isOpened():
                self.skipTest("OpenCV MP4 video encoding is unavailable.")
            for frame_index in range(8):
                frame = np.full(
                    (240, 320, 3),
                    frame_index * 10,
                    dtype=np.uint8,
                )
                writer.write(frame)
            writer.release()

            video_bytes = video_path.read_bytes()
            video_capture = vision_service.cv2.VideoCapture

            class RepeatedTimestampCapture:
                def __init__(self, path):
                    self._capture = video_capture(path)

                def isOpened(self):
                    return self._capture.isOpened()

                def get(self, property_id):
                    if property_id == vision_service.cv2.CAP_PROP_POS_MSEC:
                        return 100.0
                    return self._capture.get(property_id)

                def read(self):
                    return self._capture.read()

                def release(self):
                    self._capture.release()

            with patch.object(
                vision_service.cv2,
                "VideoCapture",
                RepeatedTimestampCapture,
            ):
                result = vision_service.analyze_pose_video(video_bytes)

        self.assertEqual(result["detector"], "mediapipe_pose_tasks_video")
        self.assertEqual(result["frame_count"], 8)
        timestamps = [
            observation["timestamp_ms"]
            for observation in result["observations"]
        ]
        self.assertTrue(
            all(
                later > earlier
                for earlier, later in zip(timestamps, timestamps[1:])
            )
        )

    def test_positioning_endpoint_runs_tasks_inference_on_uploaded_frame(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        success, encoded = vision_service.cv2.imencode(".jpg", frame)
        self.assertTrue(success)
        image_base64 = base64.b64encode(encoded).decode("ascii")

        with self.assertLogs("app.routers.fitness", level="INFO") as logs:
            response = TestClient(app).post(
                "/api/fitness-assessment/verify-frame",
                json={
                    "test_id": "vertical_jump",
                    "image_base64": image_base64,
                    "landmarks": {},
                },
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertEqual(data["detector"], "mediapipe_tasks_blazepose")
        self.assertFalse(data["positioning_passed"])
        self.assertFalse(data["athlete_detected"])
        self.assertTrue(
            any("Positioning frame received" in entry for entry in logs.output)
        )
        self.assertTrue(
            any("Positioning frame decoded" in entry for entry in logs.output)
        )
        self.assertTrue(
            any(
                "Positioning analysis completed" in entry
                for entry in logs.output
            )
        )

    def test_missing_pose_model_returns_clear_path_free_failure(self):
        missing_path = BACKEND_ROOT / "models" / "not-installed.task"
        with patch(
            "app.services.vision_service.get_settings",
            return_value=SimpleNamespace(mediapipe_pose_model_path=missing_path),
        ):
            result = vision_service.detect_blazepose_landmarks(
                np.zeros((240, 320, 3), dtype=np.uint8)
            )

        self.assertEqual(result["detector"], "model_not_configured")
        self.assertIn("model is missing or empty", result["message"])
        self.assertNotIn(str(BACKEND_ROOT), result["message"])

    def test_invalid_pose_model_returns_path_free_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_path = Path(temp_dir) / "invalid.task"
            invalid_path.write_bytes(b"not a MediaPipe model")
            with patch(
                "app.services.vision_service.get_settings",
                return_value=SimpleNamespace(
                    mediapipe_pose_model_path=invalid_path
                ),
            ):
                result = vision_service.detect_blazepose_landmarks(
                    np.zeros((240, 320, 3), dtype=np.uint8)
                )

        self.assertEqual(result["detector"], "model_invalid")
        self.assertIn("could not be initialized", result["message"])
        self.assertNotIn(str(invalid_path), result["message"])

    def test_full_body_validation_requires_visible_head_and_both_feet(self):
        names = (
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
        landmarks = {
            name: {"x": 0.5, "y": index / 12, "visibility": 0.95}
            for index, name in enumerate(names)
        }

        result = vision_service.validate_full_body_visibility(landmarks)

        self.assertTrue(result["visible"])
        self.assertTrue(all(result["visibility_checks"].values()))

        del landmarks["nose"]
        missing_head = vision_service.validate_full_body_visibility(landmarks)
        self.assertFalse(missing_head["visible"])
        self.assertFalse(missing_head["visibility_checks"]["nose"])

    def test_catalog_has_all_assessments_and_six_exercises(self):
        catalog = get_catalog()
        ids = [a["id"] for a in catalog["assessments"]]
        self.assertEqual(
            ids,
            [
                "vertical_jump",
                "one_rm",
                "sit_and_reach",
                "ruler_drop",
                "y_balance",
                "wall_toss",
            ],
        )
        ex_ids = [e["id"] for e in catalog["strength_exercises"]]
        self.assertEqual(
            ex_ids,
            [
                "bench_press",
                "biceps_curl",
                "triceps_pushdown",
                "squat",
                "calf_raise",
                "deadlift",
            ],
        )

    def test_angle_2d_right_and_straight_angles(self):
        self.assertAlmostEqual(
            calculate_angle_2d((0, 1), (0, 0), (1, 0)),
            90.0,
            places=1,
        )
        self.assertAlmostEqual(
            calculate_angle_2d((-1, 0), (0, 0), (1, 0)),
            180.0,
            places=1,
        )

    def test_epley_1rm_formula(self):
        direct = calculate_epley_1rm(100.0, 1)
        self.assertEqual(direct["estimated_1rm_kg"], 100.0)
        self.assertFalse(direct["is_submaximal"])

        submax = calculate_epley_1rm(60.0, 5)
        self.assertAlmostEqual(submax["estimated_1rm_kg"], 70.0, places=2)
        self.assertTrue(submax["is_submaximal"])

        high_reps = calculate_epley_1rm(40.0, 12)
        self.assertIn("10 repetitions or fewer", high_reps["accuracy_note"])

        with self.assertRaises(ValueError):
            calculate_epley_1rm(0, 5)
        with self.assertRaises(ValueError):
            calculate_epley_1rm(50, 31)

    def test_vertical_jump_requires_calibration_for_cm(self):
        uncal = calculate_vertical_jump_height(500.0, 400.0, px_per_cm=None)
        self.assertFalse(uncal["calibrated"])
        self.assertIsNone(uncal["jump_height_cm"])
        self.assertEqual(uncal["unit"], "px")

        cal = calculate_vertical_jump_height(500.0, 400.0, px_per_cm=2.0)
        self.assertTrue(cal["calibrated"])
        self.assertEqual(cal["jump_height_cm"], 50.0)
        self.assertEqual(cal["unit"], "cm")

    def test_sit_and_reach_with_38cm_heel_reference(self):
        uncal = calculate_sit_and_reach(200.0, 220.0, px_per_cm=None)
        self.assertFalse(uncal["calibrated"])
        self.assertIsNone(uncal["reach_cm"])

        cal = calculate_sit_and_reach(200.0, 220.0, px_per_cm=4.0)
        self.assertTrue(cal["calibrated"])
        self.assertEqual(cal["reach_cm"], 43.0)

    def test_ruler_drop_physics_and_frame_timing(self):
        physics = calculate_ruler_drop_reaction_time(drop_distance_cm=20.0)
        self.assertEqual(physics["unit"], "ms")
        # sqrt(2 * 0.2 / 9.80665) * 1000 ~= 202.0 ms
        self.assertAlmostEqual(physics["reaction_time_ms"], 202.0, delta=0.5)

        frames = calculate_ruler_drop_reaction_time(
            release_frame=10,
            catch_frame=16,
            fps=30.0,
        )
        self.assertAlmostEqual(frames["reaction_time_ms"], 200.0, places=1)

    def test_y_balance_composite_score(self):
        score = calculate_y_balance_score(
            anterior_cm=60.0,
            posteromedial_cm=90.0,
            posterolateral_cm=90.0,
            limb_length_cm=80.0,
        )
        self.assertEqual(score["composite_score_pct"], 100.0)
        self.assertEqual(score["unit"], "% LL")

    def test_posture_verification_all_tests(self):
        standing_landmarks = {
            "left_ankle": {"x": 0.4, "y": 0.92, "visibility": 0.95},
            "right_ankle": {"x": 0.5, "y": 0.92, "visibility": 0.95},
            "left_foot_index": {"x": 0.4, "y": 0.95, "visibility": 0.95},
            "right_foot_index": {"x": 0.5, "y": 0.95, "visibility": 0.95},
            "right_shoulder": {"x": 0.5, "y": 0.2, "visibility": 0.95},
            "right_elbow": {"x": 0.5, "y": 0.35, "visibility": 0.95},
            "right_wrist": {"x": 0.5, "y": 0.5, "visibility": 0.95},
            "left_wrist": {"x": 0.4, "y": 0.5, "visibility": 0.95},
            "right_hip": {"x": 0.5, "y": 0.5, "visibility": 0.95},
            "right_knee": {"x": 0.5, "y": 0.72, "visibility": 0.95},
            "right_ankle": {"x": 0.5, "y": 0.92, "visibility": 0.95},
        }
        vj = evaluate_posture_for_test("vertical_jump", standing_landmarks)
        self.assertTrue(vj["positioning_passed"])

        empty = evaluate_posture_for_test("vertical_jump", {})
        self.assertFalse(empty["athlete_detected"])
        self.assertFalse(empty["positioning_passed"])

        # Bent knee should fail Sit and Reach check.
        bent_knee = dict(standing_landmarks)
        bent_knee["right_knee"] = {"x": 0.65, "y": 0.6, "visibility": 0.95}
        sr = evaluate_posture_for_test("sit_and_reach", bent_knee)
        self.assertFalse(sr["positioning_passed"])

        # Wall toss passes when both wrists are visible.
        wt = evaluate_posture_for_test("wall_toss", standing_landmarks)
        self.assertTrue(wt["positioning_passed"])

        # Feedback sanity.
        fb = build_feedback("one_rm", 80.0, "kg", exercise_id="squat")
        self.assertTrue(any("Squat" in line for line in fb))

    @staticmethod
    def _jump_observations():
        foot_positions = (
            [0.90] * 6
            + [0.85, 0.80, 0.75, 0.70, 0.75, 0.80, 0.85]
            + [0.90] * 3
        )
        observations = []
        for index, foot_y in enumerate(foot_positions):
            landmarks = {}
            for side, x in (("left", 0.45), ("right", 0.55)):
                landmarks.update(
                    {
                        f"{side}_hip": {
                            "x": x,
                            "y": foot_y - 0.45,
                            "visibility": 0.95,
                        },
                        f"{side}_knee": {
                            "x": x,
                            "y": foot_y - 0.25,
                            "visibility": 0.95,
                        },
                        f"{side}_ankle": {
                            "x": x,
                            "y": foot_y - 0.02,
                            "visibility": 0.95,
                        },
                        f"{side}_foot_index": {
                            "x": x,
                            "y": foot_y,
                            "visibility": 0.95,
                        },
                    }
                )
            observations.append(
                {
                    "timestamp_ms": index * 50,
                    "landmarks": landmarks,
                    "frame_quality": {"ok": True},
                }
            )
        return observations

    def test_vertical_jump_sequence_calculates_from_frame_timestamps(self):
        result = analyze_vertical_jump_sequence(self._jump_observations())

        self.assertTrue(result["detected"])
        self.assertEqual(result["attempt_status"], "completed")
        self.assertAlmostEqual(result["flight_time_seconds"], 0.35, places=3)
        self.assertEqual(result["jump_height_cm"], 15.0)
        self.assertEqual(
            result["validation_status"],
            "validated_single_leg_takeoff_landing_and_posture",
        )

    def test_vertical_jump_sequence_tolerates_single_blur_frame(self):
        observations = self._jump_observations()
        observations[8]["frame_quality"] = {"ok": False}

        result = analyze_vertical_jump_sequence(observations)

        self.assertTrue(result["detected"])
        self.assertEqual(result["attempt_status"], "completed")

    def test_vertical_jump_sequence_uses_one_visible_leg_when_other_is_occluded(self):
        observations = self._jump_observations()
        for observation in observations:
            for name in (
                "right_hip",
                "right_knee",
                "right_ankle",
                "right_foot_index",
            ):
                del observation["landmarks"][name]

        result = analyze_vertical_jump_sequence(observations)

        self.assertTrue(result["detected"])
        self.assertEqual(result["tracked_leg"], "left")
        self.assertAlmostEqual(result["flight_time_seconds"], 0.35, places=3)

    def test_vertical_jump_sequence_tolerates_temporary_landmark_loss(self):
        observations = self._jump_observations()
        for index in (8, 9):
            for name in (
                "left_ankle",
                "left_foot_index",
                "right_ankle",
                "right_foot_index",
            ):
                del observations[index]["landmarks"][name]

        result = analyze_vertical_jump_sequence(observations)

        self.assertTrue(result["detected"])
        self.assertEqual(result["missing_foot_frames"], 2)

    def test_vertical_jump_sequence_ignores_landmark_loss_after_landing(self):
        observations = self._jump_observations()
        observations.extend(
            {
                "timestamp_ms": index * 50,
                "landmarks": {},
                "frame_quality": {"ok": True},
            }
            for index in range(len(observations), len(observations) + 8)
        )

        result = analyze_vertical_jump_sequence(observations)

        self.assertTrue(result["detected"])
        self.assertEqual(result["missing_foot_frames"], 0)
        self.assertEqual(result["jump_height_cm"], 15.0)

    def test_vertical_jump_sequence_rejects_recording_without_jump(self):
        observations = self._jump_observations()
        for observation in observations:
            for side in ("left", "right"):
                observation["landmarks"][f"{side}_ankle"]["y"] = 0.88
                observation["landmarks"][f"{side}_foot_index"]["y"] = 0.90

        result = analyze_vertical_jump_sequence(observations)

        self.assertFalse(result["detected"])
        self.assertEqual(result["attempt_status"], "incomplete")
        self.assertIn("No takeoff", result["reason"])

    def test_vertical_jump_sequence_rejects_missing_landing(self):
        observations = self._jump_observations()
        for index in range(10, len(observations)):
            for side in ("left", "right"):
                observations[index]["landmarks"][f"{side}_ankle"]["y"] = 0.70
                observations[index]["landmarks"][f"{side}_foot_index"]["y"] = 0.72

        result = analyze_vertical_jump_sequence(observations)

        self.assertFalse(result["detected"])
        self.assertEqual(result["attempt_status"], "incomplete")
        self.assertIn("landing was not captured", result["reason"])

    def test_vertical_jump_sequence_rejects_timestamp_gap(self):
        observations = self._jump_observations()
        observations[10]["timestamp_ms"] += 500
        for index in range(11, len(observations)):
            observations[index]["timestamp_ms"] += 500

        result = analyze_vertical_jump_sequence(observations)

        self.assertFalse(result["detected"])
        self.assertEqual(result["attempt_status"], "invalid")
        self.assertIn("gap over 350 ms", result["reason"])

    def test_vertical_jump_sequence_rejects_different_landing_posture(self):
        observations = self._jump_observations()
        for side in ("left", "right"):
            observations[13]["landmarks"][f"{side}_knee"]["x"] += 0.3

        result = analyze_vertical_jump_sequence(observations)

        self.assertFalse(result["detected"])
        self.assertEqual(result["attempt_status"], "invalid")
        self.assertIn("posture differed", result["reason"])

    def test_vertical_jump_video_endpoint_returns_validated_calculation(self):
        analysis = {
            "detector": "test_pose_video",
            "frame_count": len(self._jump_observations()),
            "duration_seconds": 0.8,
            "observations": self._jump_observations(),
        }
        with patch(
            "app.routers.fitness.analyze_pose_video",
            return_value=analysis,
        ):
            response = TestClient(app).post(
                "/api/fitness-assessment/analyze-video/vertical-jump",
                files={"video": ("jump.mp4", b"video-bytes", "video/mp4")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()["data"]
        self.assertTrue(data["ai_assessment"])
        self.assertEqual(data["result_value"], 15.0)
        self.assertEqual(data["jump_height_cm"], 15.0)
        self.assertAlmostEqual(data["flight_time_seconds"], 0.35, places=3)
        self.assertEqual(data["assessment_status"], "completed")
        self.assertEqual(data["unit"], "cm")

    def test_vertical_jump_video_endpoint_never_scores_when_pose_is_unavailable(self):
        with patch(
            "app.routers.fitness.analyze_pose_video",
            side_effect=ValueError("Pose Landmarker is not configured."),
        ):
            response = TestClient(app).post(
                "/api/fitness-assessment/analyze-video/vertical-jump",
                files={"video": ("jump.mp4", b"video-bytes", "video/mp4")},
            )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["message"],
            "Pose Landmarker is not configured.",
        )
        self.assertNotIn("data", response.json())

    def test_analysis_endpoint_calculates_measured_vertical_jump(self):
        response = analyze_assessment_session(
            AnalyzeSessionRequest(
                test_id="vertical_jump",
                standing_reach_cm=218.0,
                peak_reach_cm=263.5,
            )
        )
        self.assertEqual(response["data"]["result_value"], 45.5)
        self.assertEqual(response["data"]["unit"], "cm")
        self.assertTrue(response["data"]["calibrated"])

    def test_analysis_endpoint_calculates_all_manual_assessments(self):
        cases = [
            (
                {
                    "test_id": "one_rm",
                    "exercise_id": "squat",
                    "weight_kg": 60.0,
                    "reps": 5,
                },
                70.0,
                "kg",
            ),
            (
                {"test_id": "sit_and_reach", "sit_and_reach_cm": 42.0},
                42.0,
                "cm",
            ),
            (
                {"test_id": "ruler_drop", "drop_distance_cm": 20.0},
                202.0,
                "ms",
            ),
            (
                {
                    "test_id": "y_balance",
                    "anterior_cm": 60.0,
                    "posteromedial_cm": 90.0,
                    "posterolateral_cm": 90.0,
                    "limb_length_cm": 80.0,
                },
                100.0,
                "% LL",
            ),
            (
                {
                    "test_id": "wall_toss",
                    "manual_catches": 24,
                    "duration_seconds": 30.0,
                },
                24,
                "catches",
            ),
        ]
        for payload, expected_value, expected_unit in cases:
            with self.subTest(test_id=payload["test_id"]):
                response = analyze_assessment_session(
                    AnalyzeSessionRequest(**payload)
                )
                self.assertAlmostEqual(
                    response["data"]["result_value"], expected_value, places=1
                )
                self.assertEqual(response["data"]["unit"], expected_unit)

    def test_vertical_jump_rejects_peak_below_standing_reach(self):
        with self.assertRaises(HTTPException):
            analyze_assessment_session(
                AnalyzeSessionRequest(
                    test_id="vertical_jump",
                    standing_reach_cm=250.0,
                    peak_reach_cm=240.0,
                )
            )

    def test_vertical_jump_requires_both_manual_reach_measurements(self):
        with self.assertRaises(HTTPException):
            analyze_assessment_session(
                AnalyzeSessionRequest(
                    test_id="vertical_jump",
                    standing_reach_cm=220.0,
                )
            )

    def test_blazepose_topology_has_all_33_landmarks(self):
        self.assertEqual(len(vision_service._BLAZEPOSE_INDEX_TO_NAME), 33)
        self.assertEqual(
            set(vision_service._BLAZEPOSE_INDEX_TO_NAME.keys()),
            set(range(33)),
        )
        names = set(vision_service._BLAZEPOSE_INDEX_TO_NAME.values())
        for a, b in vision_service.BLAZEPOSE_CONNECTIONS:
            self.assertIn(a, names)
            self.assertIn(b, names)

    def test_bilateral_joint_angles_and_unreliable_gating(self):
        landmarks = {
            "left_shoulder": {"x": 0.4, "y": 0.2, "visibility": 0.9},
            "right_shoulder": {"x": 0.6, "y": 0.2, "visibility": 0.9},
            "left_elbow": {"x": 0.35, "y": 0.35, "visibility": 0.9},
            "right_elbow": {"x": 0.65, "y": 0.35, "visibility": 0.9},
            "left_wrist": {"x": 0.35, "y": 0.5, "visibility": 0.2},  # unreliable!
            "right_wrist": {"x": 0.65, "y": 0.5, "visibility": 0.9},
            "left_hip": {"x": 0.42, "y": 0.5, "visibility": 0.9},
            "right_hip": {"x": 0.58, "y": 0.5, "visibility": 0.9},
            "left_knee": {"x": 0.42, "y": 0.7, "visibility": 0.9},
            "right_knee": {"x": 0.58, "y": 0.7, "visibility": 0.9},
            "left_ankle": {"x": 0.42, "y": 0.9, "visibility": 0.9},
            "right_ankle": {"x": 0.58, "y": 0.9, "visibility": 0.9},
            "left_foot_index": {"x": 0.42, "y": 0.95, "visibility": 0.9},
            "right_foot_index": {"x": 0.58, "y": 0.95, "visibility": 0.9},
        }
        angles = calculate_joint_angles(landmarks, min_visibility=0.55)
        self.assertIn("right_elbow_deg", angles)
        self.assertNotIn("left_elbow_deg", angles)
        self.assertIn("left_knee_deg", angles)
        self.assertIn("right_knee_deg", angles)
        self.assertIn("left_ankle_deg", angles)
        self.assertIn("trunk_lean_deg", angles)
        self.assertAlmostEqual(angles["trunk_lean_deg"], 0.0, places=1)
        self.assertAlmostEqual(angles["hip_tilt_deg"], 0.0, places=1)

    def test_posture_correction_skips_unreliable_landmarks(self):
        unreliable = {
            "left_hip": {"x": 0.42, "y": 0.5, "visibility": 0.3},
            "right_hip": {"x": 0.58, "y": 0.5, "visibility": 0.3},
            "left_knee": {"x": 0.49, "y": 0.7, "visibility": 0.3},
            "right_knee": {"x": 0.51, "y": 0.7, "visibility": 0.3},
            "left_ankle": {"x": 0.42, "y": 0.9, "visibility": 0.3},
            "right_ankle": {"x": 0.58, "y": 0.9, "visibility": 0.3},
        }
        result = evaluate_posture_for_test("y_balance", unreliable)
        self.assertEqual(result["angles"], {})
        self.assertFalse(
            any("cave inward" in c["message"] for c in result["posture_corrections"])
        )

    def test_y_balance_sequence_analysis(self):
        observations = []
        for i in range(12):
            observations.append(
                {
                    "timestamp_ms": i * 100.0,
                    "landmarks": {
                        "left_shoulder": {"x": 0.45, "y": 0.2, "visibility": 0.9},
                        "right_shoulder": {"x": 0.55, "y": 0.2, "visibility": 0.9},
                        "left_hip": {"x": 0.45, "y": 0.5, "visibility": 0.9},
                        "right_hip": {"x": 0.55, "y": 0.52, "visibility": 0.9},
                        "left_knee": {"x": 0.45, "y": 0.72, "visibility": 0.9},
                        "right_knee": {"x": 0.55, "y": 0.70, "visibility": 0.9},
                        "left_ankle": {"x": 0.45, "y": 0.92, "visibility": 0.9},
                        "right_ankle": {"x": 0.58, "y": 0.85, "visibility": 0.9},
                    },
                }
            )
        res = analyze_y_balance_sequence(observations)
        self.assertTrue(res["detected"])
        self.assertEqual(res["reliable_frames"], 12)
        self.assertGreater(res["single_leg_frames"], 0)


if __name__ == "__main__":
    unittest.main()
