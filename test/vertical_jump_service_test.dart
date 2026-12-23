import 'dart:convert';

import 'package:athletiq/services/api_service.dart';
import 'package:athletiq/services/fitness_service.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  test(
    'vertical jump pose sequence is submitted to the existing analyzer',
    () async {
      final service = FitnessService(
        apiService: ApiService(
          baseUrl: 'http://127.0.0.1:8000',
          client: MockClient((request) async {
            expect(request.method, 'POST');
            expect(
              request.url.path,
              '/api/fitness-assessment/analyze-pose-sequence',
            );
            final body = jsonDecode(request.body) as Map<String, dynamic>;
            expect(body['test_id'], 'vertical_jump');
            expect(body['detector'], 'mediapipe_android_blazepose');
            expect(body['observations'], isA<List>());
            return http.Response(
              jsonEncode({
                'success': true,
                'data': {
                  'result_value': 15.0,
                  'jump_height_cm': 15.0,
                  'flight_time_seconds': 0.35,
                  'assessment_status': 'completed',
                  'unit': 'cm',
                  'ai_assessment': true,
                  'details': {'detected': true},
                },
              }),
              200,
            );
          }),
        ),
      );

      final result = await service.analyzePoseSequenceRemote(
        testId: 'vertical_jump',
        observations: [
          {
            'timestamp_ms': 0,
            'landmarks': {
              'left_ankle': {'x': 0.45, 'y': 0.9},
            },
          },
        ],
      );

      expect(result['jump_height_cm'], 15.0);
      expect(result['flight_time_seconds'], 0.35);
      expect(result['assessment_status'], 'completed');
    },
  );

  test(
    'vertical jump clip is submitted to the video-analysis endpoint',
    () async {
      final service = FitnessService(
        apiService: ApiService(
          baseUrl: 'http://127.0.0.1:8000',
          client: MockClient((request) async {
            expect(request.method, 'POST');
            expect(
              request.url.path,
              '/api/fitness-assessment/analyze-video/vertical-jump',
            );
            expect(
              latin1.decode(request.bodyBytes),
              contains('name="video"; filename="jump.mp4"'),
            );
            return http.Response(
              jsonEncode({
                'success': true,
                'data': {
                  'result_value': 15.0,
                  'jump_height_cm': 15.0,
                  'flight_time_seconds': 0.35,
                  'assessment_status': 'completed',
                  'unit': 'cm',
                  'ai_assessment': true,
                  'details': {'detected': true},
                },
              }),
              200,
            );
          }),
        ),
      );

      final result = await service.analyzeVerticalJumpVideo(
        videoBytes: [0, 1, 2],
        fileName: 'jump.mp4',
        contentType: 'video/mp4',
      );

      expect(result['jump_height_cm'], 15.0);
      expect(result['flight_time_seconds'], 0.35);
      expect(result['assessment_status'], 'completed');
    },
  );
}
