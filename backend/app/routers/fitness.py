import logging
import re
import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.routers.auth import get_db
from app.schemas.fitness import (
    AnalyzePoseSequenceRequest,
    AnalyzeSessionRequest,
    Calculate1RMRequest,
    FitnessAssessmentCreateRequest,
    FitnessAssessmentUpdateRequest,
    VerifyFrameRequest,
)
from app.services.auth_service import AuthenticatedUser, get_current_firebase_user
from app.services.firebase_service import get_server_timestamp as _server_timestamp
from app.services.fitness_algorithms import (
    analyze_vertical_jump_sequence,
    analyze_y_balance_sequence,
    build_feedback,
    calculate_epley_1rm,
    calculate_ruler_drop_reaction_time,
    calculate_sit_and_reach,
    calculate_vertical_jump_height,
    calculate_y_balance_score,
    evaluate_posture_for_test,
)
from app.services.fitness_knowledge import get_catalog, get_exercise_by_id
from app.services.vision_service import (
    BLAZEPOSE_CONNECTIONS,
    analyze_pose_video,
    analyze_ruler_drop_frames,
    analyze_ruler_drop_video,
    analyze_wall_toss_frames,
    check_frame_quality,
    decode_base64_image,
    detect_blazepose_landmarks,
    validate_full_body_visibility,
)

router = APIRouter(prefix="/api/fitness-assessment", tags=["Fitness Assessment"])
logger = logging.getLogger(__name__)

COLLECTION = "fitness_assessments"
HISTORY_SUBCOLLECTION = "history"
MAX_ASSESSMENT_VIDEO_BYTES = 50 * 1024 * 1024


def _fitness_collection(db, uid: str):
    return db.collection("athletes").document(uid).collection(COLLECTION)


def _doc_id_for_assessment(category: str, exercise_id: str | None = None) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", category.strip().lower()).strip("_")
    if exercise_id:
        ex = re.sub(r"[^a-z0-9]+", "_", exercise_id.strip().lower()).strip("_")
        if ex:
            return f"{base}_{ex}"
    return base


def _serialize_doc(doc_id: str, data: dict) -> dict:
    return {
        "id": doc_id,
        "uid": data.get("uid", ""),
        "category": data.get("category", ""),
        "test_name": data.get("test_name", ""),
        "result_value": data.get("result_value"),
        "unit": data.get("unit", ""),
        "notes": data.get("notes"),
        "exercise_id": data.get("exercise_id"),
        "calibration_used": data.get("calibration_used"),
        "secondary_metrics": data.get("secondary_metrics"),
        "feedback": data.get("feedback"),
        "assessment_source": data.get("assessment_source"),
        "assessed_at": str(data.get("assessed_at")) if data.get("assessed_at") else None,
    }


@router.get("/catalog")
def get_assessment_catalog():
    """Returns the PDF-grounded catalog of 6 assessments and 6 1RM exercises."""
    return {"success": True, "data": get_catalog()}


@router.post("/calculate-1rm")
def calculate_one_rm(payload: Calculate1RMRequest):
    """Calculates estimated 1RM via the Epley formula for one of the 6 exercises."""
    exercise = get_exercise_by_id(payload.exercise_id)
    if exercise is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unknown strength exercise ID.",
        )
    try:
        result = calculate_epley_1rm(payload.weight_kg, payload.reps)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return {
        "success": True,
        "data": {
            "exercise_id": exercise["id"],
            "exercise_name": exercise["name"],
            "muscle_group": exercise["muscle_group"],
            **result,
            "feedback": build_feedback(
                "one_rm",
                result["estimated_1rm_kg"],
                "kg",
                exercise_id=exercise["id"],
                calibrated=True,
            ),
        },
    }


@router.post("/verify-frame")
def verify_assessment_frame(payload: VerifyFrameRequest):
    """Verifies athlete visibility, lighting, and starting posture on a live frame."""
    started_at = time.perf_counter()
    encoded_size = len(payload.image_base64 or "")
    logger.info(
        "Positioning frame received: test_id=%s image_base64_chars=%d "
        "client_landmarks=%s",
        payload.test_id,
        encoded_size,
        bool(payload.landmarks),
    )
    quality: dict = payload.frame_quality if isinstance(payload.frame_quality, dict) else {"ok": True, "issues": []}
    detector = (payload.detector or "client_landmarks").strip() or "client_landmarks"
    detector_message = "ok"
    landmarks = payload.landmarks or {}

    if payload.image_base64 and not landmarks:
        frame = decode_base64_image(payload.image_base64)
        if frame is None:
            logger.warning(
                "Positioning frame decode failed: test_id=%s image_base64_chars=%d",
                payload.test_id,
                encoded_size,
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Camera frame could not be decoded. Capture a new frame "
                    "and retry the positioning check."
                ),
            )
        logger.info(
            "Positioning frame decoded: test_id=%s width=%d height=%d",
            payload.test_id,
            int(frame.shape[1]),
            int(frame.shape[0]),
        )
        quality = check_frame_quality(frame)
        detection = detect_blazepose_landmarks(frame)
        detector = detection["detector"]
        detector_message = detection["message"]
        landmarks = detection["landmarks"]
    elif payload.image_base64 and not payload.frame_quality:
        frame = decode_base64_image(payload.image_base64)
        if frame is not None:
            quality = check_frame_quality(frame)

    posture = evaluate_posture_for_test(
        payload.test_id,
        landmarks,
        exercise_id=payload.exercise_id,
    )
    full_body = validate_full_body_visibility(landmarks)

    guidance = list(quality.get("issues", []))
    if not landmarks and detector in (
        "unavailable",
        "model_not_configured",
        "model_invalid",
        "runtime_blocked",
    ):
        guidance = [detector_message, *guidance]
    else:
        guidance.extend(posture["guidance"])
    requires_full_body = payload.test_id == "vertical_jump"
    if requires_full_body:
        for tip in full_body["guidance"]:
            if tip not in guidance:
                guidance.append(tip)

    passed = bool(
        quality.get("ok", True)
        and posture["positioning_passed"]
        and (full_body["visible"] if requires_full_body else True)
    )
    data: dict = {
        "detector": detector,
        "detector_message": detector_message,
        "frame_quality": quality,
        "athlete_detected": posture["athlete_detected"],
        "positioning_passed": passed,
        "visibility_checks": posture["visibility_checks"],
        "full_body_visible": full_body["visible"],
        "full_body_checks": full_body["visibility_checks"],
        "missing_landmarks": full_body.get("missing_landmarks", []),
        "unreliable_landmarks": full_body.get("unreliable_landmarks", []),
        "body_height_fraction": full_body["body_height_fraction"],
        "bounding_box": full_body.get("bounding_box"),
        "landmark_count": len(landmarks),
        "angles": posture["angles"],
        "joint_positions": posture.get("joint_positions", {}),
        "posture_corrections": posture.get("posture_corrections", []),
        "movement_status": posture.get("movement_status", "no_athlete"),
        "guidance": guidance,
    }
    if payload.return_landmarks:
        data["landmarks"] = landmarks
        data["skeleton_connections"] = BLAZEPOSE_CONNECTIONS

    response = {"success": True, "data": data}
    logger.info(
        "Positioning analysis completed: test_id=%s detector=%s "
        "landmark_count=%d athlete_detected=%s positioning_passed=%s "
        "elapsed_ms=%.1f",
        payload.test_id,
        detector,
        len(landmarks),
        posture["athlete_detected"],
        passed,
        (time.perf_counter() - started_at) * 1000,
    )
    return response


async def _read_validated_video_bytes(video: UploadFile) -> bytes:
    if video.content_type not in (
        "video/mp4",
        "video/quicktime",
        "video/webm",
        "application/octet-stream",
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a recorded MP4, MOV, or WebM video.",
        )

    video_bytes = await video.read(MAX_ASSESSMENT_VIDEO_BYTES + 1)
    if len(video_bytes) > MAX_ASSESSMENT_VIDEO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Assessment video must be 50 MB or smaller.",
        )
    return video_bytes


@router.post("/analyze-pose-sequence")
def analyze_pose_sequence(payload: AnalyzePoseSequenceRequest):
    """Analyzes real timestamped 33-landmark BlazePose observations from Android on-device inference."""
    observations = [obs.model_dump() for obs in payload.observations]
    frame_count = len(observations)
    duration_s = round(
        max(0.0, (observations[-1]["timestamp_ms"] - observations[0]["timestamp_ms"]) / 1000.0),
        3,
    ) if frame_count >= 2 else 0.0

    if payload.test_id == "vertical_jump":
        result = analyze_vertical_jump_sequence(observations)
        if not result.get("detected"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=result.get("reason", "Could not detect a valid vertical jump."),
            )
        return {
            "success": True,
            "data": {
                "test_id": "vertical_jump",
                "result_value": result["jump_height_cm"],
                "jump_height_cm": result["jump_height_cm"],
                "flight_time_seconds": result["flight_time_seconds"],
                "assessment_status": result["attempt_status"],
                "takeoff_timestamp_ms": result["takeoff_timestamp_ms"],
                "landing_timestamp_ms": result["landing_timestamp_ms"],
                "unit": "cm",
                "calibrated": True,
                "ai_assessment": True,
                "detector": payload.detector,
                "frame_count": frame_count,
                "duration_seconds": duration_s,
                "details": result,
                "feedback": [
                    *build_feedback("vertical_jump", result["jump_height_cm"], "cm"),
                    *result.get("posture_feedback", []),
                ],
            },
        }

    if payload.test_id == "y_balance":
        result = analyze_y_balance_sequence(observations)
        if not result.get("detected"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=result.get("reason", "Insufficient landmarks for Y-Balance analysis."),
            )
        return {
            "success": True,
            "data": {
                "test_id": "y_balance",
                "calibrated": False,
                "ai_assessment": True,
                "detector": payload.detector,
                "frame_count": frame_count,
                "duration_seconds": duration_s,
                "details": result,
                "feedback": result.get("posture_feedback", []),
            },
        }

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported pose-sequence assessment test.",
    )


@router.post("/analyze-video/vertical-jump")
async def analyze_vertical_jump_video(
    video: UploadFile = File(...),
):
    """Analyzes a recorded, timestamped Pose sequence for one vertical jump."""
    video_bytes = await _read_validated_video_bytes(video)

    try:
        analysis = await run_in_threadpool(analyze_pose_video, video_bytes)
        result = analyze_vertical_jump_sequence(analysis["observations"])
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    if not result["detected"]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result["reason"],
        )

    return {
        "success": True,
        "data": {
            "test_id": "vertical_jump",
            "result_value": result["jump_height_cm"],
            "jump_height_cm": result["jump_height_cm"],
            "flight_time_seconds": result["flight_time_seconds"],
            "assessment_status": result["attempt_status"],
            "takeoff_timestamp_ms": result["takeoff_timestamp_ms"],
            "landing_timestamp_ms": result["landing_timestamp_ms"],
            "unit": "cm",
            "calibrated": True,
            "ai_assessment": True,
            "detector": analysis["detector"],
            "frame_count": analysis["frame_count"],
            "duration_seconds": analysis["duration_seconds"],
            "details": result,
            "feedback": [
                *build_feedback("vertical_jump", result["jump_height_cm"], "cm"),
                *result.get("posture_feedback", []),
            ],
        },
    }


@router.post("/analyze-video/ruler-drop")
async def analyze_ruler_drop_video_endpoint(
    video: UploadFile = File(...),
):
    """Detects ruler release & catch timing via OpenCV motion analysis."""
    video_bytes = await _read_validated_video_bytes(video)
    try:
        result = await run_in_threadpool(analyze_ruler_drop_video, video_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    if not result.get("detected"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result.get("reason", "Ruler release/catch was not detected."),
        )

    return {
        "success": True,
        "data": {
            "test_id": "ruler_drop",
            "result_value": result["reaction_time_ms"],
            "unit": "ms",
            "calibrated": True,
            "ai_assessment": True,
            "detector": "opencv_motion_timing",
            "details": result,
            "feedback": build_feedback(
                "ruler_drop", result["reaction_time_ms"], "ms"
            ),
        },
    }


@router.post("/analyze-video/y-balance")
async def analyze_y_balance_video_endpoint(
    video: UploadFile = File(...),
):
    """Analyzes Y-Balance stance stability, hip tilt, knee alignment, and trunk lean."""
    video_bytes = await _read_validated_video_bytes(video)
    try:
        analysis = await run_in_threadpool(analyze_pose_video, video_bytes)
        result = analyze_y_balance_sequence(analysis["observations"])
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    if not result.get("detected"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result.get("reason", "Insufficient landmarks for Y-Balance analysis."),
        )

    return {
        "success": True,
        "data": {
            "test_id": "y_balance",
            "calibrated": False,
            "ai_assessment": True,
            "detector": analysis["detector"],
            "frame_count": analysis["frame_count"],
            "duration_seconds": analysis["duration_seconds"],
            "details": result,
            "feedback": result.get("posture_feedback", []),
        },
    }



@router.post("/analyze-session")
def analyze_assessment_session(payload: AnalyzeSessionRequest):
    """Runs test-specific biomechanical/OpenCV calculations without fabricating values."""
    try:
        if payload.test_id == "vertical_jump":
            if (
                payload.standing_reach_cm is not None
                or payload.peak_reach_cm is not None
            ):
                if (
                    payload.standing_reach_cm is None
                    or payload.peak_reach_cm is None
                ):
                    raise ValueError(
                        "Both standing and peak reach measurements are required."
                    )
                if payload.peak_reach_cm < payload.standing_reach_cm:
                    raise ValueError(
                        "Peak jump reach must be greater than or equal to standing reach."
                    )
                height_cm = round(
                    payload.peak_reach_cm - payload.standing_reach_cm, 1
                )
                res = {
                    "calibrated": True,
                    "jump_height_cm": height_cm,
                    "standing_reach_cm": payload.standing_reach_cm,
                    "peak_reach_cm": payload.peak_reach_cm,
                    "unit": "cm",
                    "method": "measured_reach_difference",
                }
                return {
                    "success": True,
                    "data": {
                        "test_id": payload.test_id,
                        "result_value": height_cm,
                        "unit": "cm",
                        "calibrated": True,
                        "details": res,
                        "feedback": build_feedback(
                            payload.test_id, height_cm, "cm"
                        ),
                    },
                }
            if (
                payload.standing_reach_y_px is None
                or payload.peak_reach_y_px is None
            ):
                raise ValueError(
                    "Standing reach and peak jump positions are required."
                )
            res = calculate_vertical_jump_height(
                payload.standing_reach_y_px,
                payload.peak_reach_y_px,
                px_per_cm=payload.px_per_cm,
            )
            value = res["jump_height_cm"]
            unit = res["unit"]
            return {
                "success": True,
                "data": {
                    "test_id": payload.test_id,
                    "result_value": value if res["calibrated"] else res["pixel_displacement"],
                    "unit": unit,
                    "calibrated": res["calibrated"],
                    "details": res,
                    "feedback": build_feedback(
                        payload.test_id, value, unit, calibrated=res["calibrated"]
                    ),
                },
            }

        if payload.test_id == "one_rm":
            if payload.weight_kg is None or payload.reps is None:
                raise ValueError("Weight (kg) and repetitions are required for 1RM.")
            res = calculate_epley_1rm(payload.weight_kg, payload.reps)
            return {
                "success": True,
                "data": {
                    "test_id": payload.test_id,
                    "exercise_id": payload.exercise_id,
                    "result_value": res["estimated_1rm_kg"],
                    "unit": "kg",
                    "calibrated": True,
                    "details": res,
                    "feedback": build_feedback(
                        payload.test_id,
                        res["estimated_1rm_kg"],
                        "kg",
                        exercise_id=payload.exercise_id,
                        calibrated=True,
                    ),
                },
            }

        if payload.test_id == "sit_and_reach":
            if payload.sit_and_reach_cm is not None:
                result_cm = round(payload.sit_and_reach_cm, 1)
                res = {
                    "calibrated": True,
                    "reach_cm": result_cm,
                    "heel_reference_cm": 38.0,
                    "unit": "cm",
                    "method": "measured_test_device_reading",
                }
                return {
                    "success": True,
                    "data": {
                        "test_id": payload.test_id,
                        "result_value": result_cm,
                        "unit": "cm",
                        "calibrated": True,
                        "details": res,
                        "feedback": build_feedback(
                            payload.test_id, result_cm, "cm"
                        ),
                    },
                }
            if payload.zero_line_x_px is None or payload.fingertip_x_px is None:
                raise ValueError(
                    "Heel/zero line and fingertip positions are required."
                )
            res = calculate_sit_and_reach(
                payload.zero_line_x_px,
                payload.fingertip_x_px,
                px_per_cm=payload.px_per_cm,
                heel_reference_cm=payload.heel_reference_cm,
            )
            value = res["reach_cm"]
            return {
                "success": True,
                "data": {
                    "test_id": payload.test_id,
                    "result_value": value if res["calibrated"] else res["pixel_displacement"],
                    "unit": res["unit"],
                    "calibrated": res["calibrated"],
                    "details": res,
                    "feedback": build_feedback(
                        payload.test_id, value, res["unit"], calibrated=res["calibrated"]
                    ),
                },
            }

        if payload.test_id == "ruler_drop":
            if payload.frames_base64 and payload.fps:
                decoded = [
                    img
                    for b64 in payload.frames_base64
                    if (img := decode_base64_image(b64)) is not None
                ]
                cv_res = analyze_ruler_drop_frames(decoded, payload.fps)
                if not cv_res.get("detected"):
                    raise ValueError(cv_res.get("reason", "Ruler drop not detected."))
                return {
                    "success": True,
                    "data": {
                        "test_id": payload.test_id,
                        "result_value": cv_res["reaction_time_ms"],
                        "unit": "ms",
                        "calibrated": True,
                        "details": cv_res,
                        "feedback": build_feedback(
                            payload.test_id, cv_res["reaction_time_ms"], "ms"
                        ),
                    },
                }

            res = calculate_ruler_drop_reaction_time(
                drop_distance_cm=payload.drop_distance_cm,
                release_frame=payload.release_frame,
                catch_frame=payload.catch_frame,
                fps=payload.fps,
            )
            return {
                "success": True,
                "data": {
                    "test_id": payload.test_id,
                    "result_value": res["reaction_time_ms"],
                    "unit": "ms",
                    "calibrated": True,
                    "details": res,
                    "feedback": build_feedback(
                        payload.test_id, res["reaction_time_ms"], "ms"
                    ),
                },
            }

        if payload.test_id == "y_balance":
            if (
                payload.anterior_cm is None
                or payload.posteromedial_cm is None
                or payload.posterolateral_cm is None
                or payload.limb_length_cm is None
            ):
                raise ValueError(
                    "Anterior, posteromedial, posterolateral reaches and limb length (cm) are required."
                )
            res = calculate_y_balance_score(
                anterior_cm=payload.anterior_cm,
                posteromedial_cm=payload.posteromedial_cm,
                posterolateral_cm=payload.posterolateral_cm,
                limb_length_cm=payload.limb_length_cm,
            )
            return {
                "success": True,
                "data": {
                    "test_id": payload.test_id,
                    "result_value": res["composite_score_pct"],
                    "unit": "% LL",
                    "calibrated": True,
                    "details": res,
                    "feedback": build_feedback(
                        payload.test_id, res["composite_score_pct"], "% LL"
                    ),
                },
            }

        if payload.test_id == "wall_toss":
            if payload.frames_base64:
                decoded = [
                    img
                    for b64 in payload.frames_base64
                    if (img := decode_base64_image(b64)) is not None
                ]
                cv_res = analyze_wall_toss_frames(decoded, payload.duration_seconds)
                if not cv_res.get("detected"):
                    raise ValueError(cv_res.get("reason", "Ball motion not detected."))
                return {
                    "success": True,
                    "data": {
                        "test_id": payload.test_id,
                        "result_value": cv_res["catches"],
                        "unit": "catches",
                        "calibrated": True,
                        "details": cv_res,
                        "feedback": build_feedback(
                            payload.test_id, float(cv_res["catches"]), "catches"
                        ),
                    },
                }

            if payload.manual_catches is None:
                raise ValueError(
                    "Provide camera frames for OpenCV tracking or enter counted catches."
                )
            return {
                "success": True,
                "data": {
                    "test_id": payload.test_id,
                    "result_value": payload.manual_catches,
                    "unit": "catches",
                    "calibrated": True,
                    "details": {
                        "catches": payload.manual_catches,
                        "duration_seconds": payload.duration_seconds,
                        "method": "manual_verified_count",
                    },
                    "feedback": build_feedback(
                        payload.test_id, float(payload.manual_catches), "catches"
                    ),
                },
            }

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported assessment test.",
    )


@router.post("", status_code=status.HTTP_201_CREATED)
def create_fitness_assessment(
    payload: FitnessAssessmentCreateRequest,
    current_user: AuthenticatedUser = Depends(get_current_firebase_user),
    db=Depends(get_db),
):
    doc_id = _doc_id_for_assessment(payload.category, payload.exercise_id)
    doc_data = {
        "uid": current_user.uid,
        "category": payload.category,
        "test_name": payload.test_name.strip(),
        "result_value": payload.result_value,
        "unit": payload.unit.strip(),
        "notes": payload.notes.strip() if payload.notes else None,
        "exercise_id": payload.exercise_id,
        "calibration_used": payload.calibration_used,
        "secondary_metrics": payload.secondary_metrics,
        "feedback": payload.feedback,
        "assessment_source": payload.assessment_source,
        "status": "completed",
        "is_draft": False,
        "assessed_at": _server_timestamp(),
        "updated_at": _server_timestamp(),
    }
    doc_ref = _fitness_collection(db, current_user.uid).document(doc_id)
    history_ref = doc_ref.collection(HISTORY_SUBCOLLECTION).document()
    batch = db.batch()
    batch.set(doc_ref, doc_data, merge=True)
    batch.set(history_ref, doc_data)
    batch.commit()
    return {
        "success": True,
        "message": "Fitness assessment saved",
        "data": _serialize_doc(doc_ref.id, doc_data),
    }


@router.get("")
def get_fitness_assessments(
    current_user: AuthenticatedUser = Depends(get_current_firebase_user),
    db=Depends(get_db),
):
    docs = list(_fitness_collection(db, current_user.uid).stream())
    if not docs:
        docs = list(
            db.collection(COLLECTION)
            .where("uid", "==", current_user.uid)
            .stream()
        )
    records = [_serialize_doc(d.id, d.to_dict() or {}) for d in docs]
    return {"success": True, "data": records}


@router.get("/history")
def get_fitness_assessment_history(
    current_user: AuthenticatedUser = Depends(get_current_firebase_user),
    db=Depends(get_db),
):
    docs = list(_fitness_collection(db, current_user.uid).stream())
    records = [_serialize_doc(d.id, d.to_dict() or {}) for d in docs]
    return {"success": True, "data": records}


@router.put("/{assessment_id}")
def update_fitness_assessment(
    assessment_id: str,
    payload: FitnessAssessmentUpdateRequest,
    current_user: AuthenticatedUser = Depends(get_current_firebase_user),
    db=Depends(get_db),
):
    doc_ref = _fitness_collection(db, current_user.uid).document(assessment_id)
    snapshot = doc_ref.get()
    if not snapshot.exists:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Fitness assessment not found.",
        )
    existing = snapshot.to_dict() or {}
    if existing.get("uid") != current_user.uid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to update this assessment.",
        )
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    updates["updated_at"] = _server_timestamp()
    doc_ref.set(updates, merge=True)
    return {
        "success": True,
        "message": "Fitness assessment updated",
        "data": _serialize_doc(assessment_id, {**existing, **updates}),
    }


@router.delete("/{assessment_id}")
def delete_fitness_assessment(
    assessment_id: str,
    current_user: AuthenticatedUser = Depends(get_current_firebase_user),
    db=Depends(get_db),
):
    doc_ref = _fitness_collection(db, current_user.uid).document(assessment_id)
    snapshot = doc_ref.get()
    if not snapshot.exists:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Fitness assessment not found.",
        )
    existing = snapshot.to_dict() or {}
    if existing.get("uid") != current_user.uid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to delete this assessment.",
        )
    doc_ref.delete()
    return {"success": True, "message": "Fitness assessment deleted"}
