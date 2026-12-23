import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

/// Exception thrown when an AthletiQ backend API call fails.
enum ApiFailureKind {
  connection,
  connectionRefused,
  hostResolution,
  timeout,
  http,
  invalidResponse,
}

class ApiException implements Exception {
  const ApiException({
    required this.message,
    this.statusCode,
    this.kind = ApiFailureKind.invalidResponse,
  });

  final int? statusCode;
  final String message;
  final ApiFailureKind kind;

  @override
  String toString() => 'ApiException($statusCode): $message';
}

/// Reusable HTTP client for communicating with the FastAPI backend.
class ApiService {
  ApiService({
    http.Client? client,
    String? baseUrl,
    this.timeout = const Duration(seconds: 15),
  }) : _client = client ?? http.Client(),
       _baseUrlOverride = baseUrl;

  static const String _envBaseUrl = String.fromEnvironment('API_BASE_URL');
  static const String _physicalAndroidBaseUrl = String.fromEnvironment(
    'PHYSICAL_ANDROID_API_URL',
    defaultValue: 'http://172.20.10.3:8000',
  );
  static const bool _isAndroidEmulator = bool.fromEnvironment(
    'ANDROID_EMULATOR',
    defaultValue: false,
  );
  static const String _androidEmulatorBaseUrl = String.fromEnvironment(
    'ANDROID_EMULATOR_API_URL',
    defaultValue: 'http://10.0.2.2:8000',
  );

  static String? _runtimeBaseUrl;

  /// Runtime backend URL override configured from the app UI or auto-discovery.
  static String? get runtimeBaseUrl => _runtimeBaseUrl;

  /// Updates the process-wide runtime backend URL (pass null/empty to reset).
  static void setRuntimeBaseUrl(String? url) {
    final trimmed = url?.trim() ?? '';
    _runtimeBaseUrl = trimmed.isEmpty ? null : _stripTrailingSlash(trimmed);
  }

  final http.Client _client;
  final String? _baseUrlOverride;
  final Duration timeout;

  /// Resolves the backend URL from explicit configuration or platform defaults.
  String get baseUrl {
    final override = _baseUrlOverride?.trim();
    if (override != null && override.isNotEmpty) {
      return _stripTrailingSlash(override);
    }
    if (_runtimeBaseUrl != null && _runtimeBaseUrl!.isNotEmpty) {
      return _runtimeBaseUrl!;
    }
    if (_envBaseUrl.trim().isNotEmpty) {
      return _stripTrailingSlash(_envBaseUrl.trim());
    }
    if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
      return _stripTrailingSlash(
        _isAndroidEmulator
            ? _androidEmulatorBaseUrl
            : _physicalAndroidBaseUrl,
      );
    }
    return 'http://127.0.0.1:8000';
  }

  /// Checks `/health` against [baseUrl] (or [candidateUrl] if supplied).
  Future<bool> checkHealth({
    String? candidateUrl,
    Duration requestTimeout = const Duration(seconds: 3),
  }) async {
    final targetBase = _stripTrailingSlash(candidateUrl ?? baseUrl);
    try {
      final response = await _client
          .get(
            Uri.parse('$targetBase/health'),
            headers: const {'Accept': 'application/json'},
          )
          .timeout(requestTimeout);
      if (response.statusCode < 200 || response.statusCode >= 300) {
        return false;
      }
      final raw = jsonDecode(response.body);
      return raw is Map && raw['status'] == 'healthy';
    } catch (_) {
      return false;
    }
  }

  /// Probes the active URL and common local development URLs (adb reverse & LAN)
  /// and saves the first healthy backend URL to [runtimeBaseUrl].
  Future<String?> discoverReachableBaseUrl({
    List<String> extraCandidates = const [],
  }) async {
    final candidates = <String>{
      baseUrl,
      if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) ...[
        'http://127.0.0.1:8000',
        _stripTrailingSlash(_physicalAndroidBaseUrl),
        if (_isAndroidEmulator) _stripTrailingSlash(_androidEmulatorBaseUrl),
      ],
      ...extraCandidates
          .map((e) => e.trim())
          .where((e) => e.isNotEmpty)
          .map(_stripTrailingSlash),
    };

    for (final candidate in candidates) {
      if (await checkHealth(candidateUrl: candidate)) {
        setRuntimeBaseUrl(candidate);
        return candidate;
      }
    }
    return null;
  }

  String _connectionFailureMessage({required bool timedOut}) {
    final target = Uri.tryParse(baseUrl);
    final address = target == null ? baseUrl : '${target.host}:${target.port}';
    final cause = timedOut
        ? 'The request to $address timed out.'
        : 'Could not connect to $address.';
    return '$cause Check that the phone and computer are on the same Wi-Fi, '
        'FastAPI is listening on 0.0.0.0:8000, and the computer firewall allows port 8000.';
  }

  ApiException _networkException(String details) {
    final normalized = details.toLowerCase();
    if (normalized.contains('timed out') ||
        normalized.contains('connection timeout') ||
        normalized.contains('errno = 110') ||
        normalized.contains('errno = 10060')) {
      return ApiException(
        message: _connectionFailureMessage(timedOut: true),
        kind: ApiFailureKind.timeout,
      );
    }
    if (normalized.contains('failed host lookup') ||
        normalized.contains('name or service not known') ||
        normalized.contains('nodename nor servname') ||
        normalized.contains('no address associated with hostname') ||
        normalized.contains('temporary failure in name resolution')) {
      return ApiException(
        message:
            'Could not resolve the backend host. Check the configured API URL: $baseUrl.',
        kind: ApiFailureKind.hostResolution,
      );
    }
    if (normalized.contains('connection refused') ||
        normalized.contains('actively refused') ||
        normalized.contains('errno = 111') ||
        normalized.contains('errno = 10061')) {
      final target = Uri.tryParse(baseUrl);
      final address = target == null ? baseUrl : '${target.host}:${target.port}';
      return ApiException(
        message:
            'The connection to $address was refused. Confirm FastAPI is running and listening on the configured port.',
        kind: ApiFailureKind.connectionRefused,
      );
    }
    return ApiException(
      message: _connectionFailureMessage(timedOut: false),
      kind: ApiFailureKind.connection,
    );
  }

  static String _stripTrailingSlash(String value) {
    return value.endsWith('/') ? value.substring(0, value.length - 1) : value;
  }

  /// Sends a JSON `POST` request to [path] and returns the decoded JSON map.
  Future<Map<String, dynamic>> postJson(
    String path, {
    required Map<String, dynamic> body,
    String? bearerToken,
    Duration? requestTimeout,
  }) => _sendJson(
    'POST',
    path,
    body: body,
    bearerToken: bearerToken,
    requestTimeout: requestTimeout,
  );

  /// Sends a JSON `GET` request to [path] and returns the decoded JSON map.
  Future<Map<String, dynamic>> getJson(String path, {String? bearerToken}) =>
      _sendJson('GET', path, bearerToken: bearerToken);

  /// Sends a JSON `PUT` request to [path] and returns the decoded JSON map.
  Future<Map<String, dynamic>> putJson(
    String path, {
    required Map<String, dynamic> body,
    String? bearerToken,
  }) => _sendJson('PUT', path, body: body, bearerToken: bearerToken);

  /// Sends a JSON `DELETE` request to [path] and returns the decoded JSON map.
  Future<Map<String, dynamic>> deleteJson(String path, {String? bearerToken}) =>
      _sendJson('DELETE', path, bearerToken: bearerToken);

  Future<Map<String, dynamic>> _sendJson(
    String method,
    String path, {
    Map<String, dynamic>? body,
    String? bearerToken,
    Duration? requestTimeout,
  }) async {
    final effectiveTimeout = requestTimeout ?? timeout;
    final normalizedPath = path.startsWith('/') ? path : '/$path';
    final uri = Uri.parse('$baseUrl$normalizedPath');

    final headers = <String, String>{
      'Content-Type': 'application/json',
      'Accept': 'application/json',
      if (bearerToken != null && bearerToken.isNotEmpty)
        'Authorization': 'Bearer $bearerToken',
    };

    late final http.Response response;
    try {
      switch (method) {
        case 'GET':
          response = await _client
              .get(uri, headers: headers)
              .timeout(effectiveTimeout);
        case 'PUT':
          response = await _client
              .put(uri, headers: headers, body: jsonEncode(body ?? const {}))
              .timeout(effectiveTimeout);
        case 'DELETE':
          response = await _client
              .delete(uri, headers: headers)
              .timeout(effectiveTimeout);
        default:
          response = await _client
              .post(uri, headers: headers, body: jsonEncode(body ?? const {}))
              .timeout(effectiveTimeout);
      }
    } on TimeoutException {
      throw ApiException(
        message: _connectionFailureMessage(timedOut: true),
        kind: ApiFailureKind.timeout,
      );
    } on SocketException catch (error) {
      throw _networkException(
        '${error.message} ${error.osError?.message ?? ''}',
      );
    } on http.ClientException catch (error) {
      throw _networkException(
        '${error.message} ${error.uri ?? ''}',
      );
    }

    Map<String, dynamic> decoded = const <String, dynamic>{};
    if (response.body.trim().isNotEmpty) {
      try {
        final raw = jsonDecode(response.body);
        if (raw is Map<String, dynamic>) {
          decoded = raw;
        }
      } on FormatException {
        throw ApiException(
          statusCode: response.statusCode,
          message: 'Received an unexpected response from the server.',
          kind: ApiFailureKind.invalidResponse,
        );
      }
    }

    if (response.statusCode >= 200 && response.statusCode < 300) {
      if (response.body.trim().isNotEmpty &&
          decoded.isEmpty &&
          response.body.trim() != '{}') {
        throw ApiException(
          statusCode: response.statusCode,
          message: 'The server response was not a JSON object.',
          kind: ApiFailureKind.invalidResponse,
        );
      }
      return decoded;
    }

    final serverMessage =
        (decoded['message'] as String?)?.trim() ??
        (decoded['detail'] is String
            ? (decoded['detail'] as String).trim()
            : null);

    throw ApiException(
      statusCode: response.statusCode,
      message: (serverMessage != null && serverMessage.isNotEmpty)
          ? serverMessage
          : _defaultErrorMessage(response.statusCode),
      kind: ApiFailureKind.http,
    );
  }

  Future<Map<String, dynamic>> postMultipart(
    String path, {
    required Map<String, String> fields,
    required List<int> fileBytes,
    required String fileField,
    required String fileName,
    required String contentType,
    Duration? requestTimeout,
  }) async {
    final effectiveTimeout = requestTimeout ?? timeout;
    final normalizedPath = path.startsWith('/') ? path : '/$path';
    final request =
        http.MultipartRequest('POST', Uri.parse('$baseUrl$normalizedPath'))
          ..headers['Accept'] = 'application/json'
          ..fields.addAll(fields)
          ..files.add(
            http.MultipartFile.fromBytes(
              fileField,
              fileBytes,
              filename: fileName,
              contentType: http.MediaType.parse(contentType),
            ),
          );

    late final http.Response response;
    try {
      response = await http.Response.fromStream(
        await _client.send(request).timeout(effectiveTimeout),
      ).timeout(effectiveTimeout);
    } on TimeoutException {
      throw ApiException(
        message: _connectionFailureMessage(timedOut: true),
        kind: ApiFailureKind.timeout,
      );
    } on SocketException catch (error) {
      throw _networkException(
        '${error.message} ${error.osError?.message ?? ''}',
      );
    } on http.ClientException catch (error) {
      throw _networkException(
        '${error.message} ${error.uri ?? ''}',
      );
    }

    Map<String, dynamic> decoded = const <String, dynamic>{};
    if (response.body.trim().isNotEmpty) {
      try {
        final raw = jsonDecode(response.body);
        if (raw is Map<String, dynamic>) decoded = raw;
      } on FormatException {
        throw ApiException(
          statusCode: response.statusCode,
          message: 'Received an unexpected response from the server.',
          kind: ApiFailureKind.invalidResponse,
        );
      }
    }
    if (response.statusCode >= 200 && response.statusCode < 300) {
      return decoded;
    }

    final serverMessage = decoded['message'] is String
        ? (decoded['message'] as String).trim()
        : null;
    final detail = decoded['detail'];
    final detailMessage = detail is String
        ? detail.trim()
        : detail is Map
        ? (detail['message'] as String?)?.trim()
        : null;
    throw ApiException(
      statusCode: response.statusCode,
      message: serverMessage?.isNotEmpty == true
          ? serverMessage!
          : detailMessage?.isNotEmpty == true
          ? detailMessage!
          : 'Video analysis failed (HTTP ${response.statusCode}).',
      kind: ApiFailureKind.http,
    );
  }

  String _defaultErrorMessage(int statusCode) {
    switch (statusCode) {
      case 400:
        return 'Invalid registration information. Please review your details.';
      case 401:
        return 'Authentication session expired. Please try again.';
      case 409:
        return 'An athlete profile with conflicting details already exists.';
      case 500:
      case 502:
      case 503:
        return 'Server error while saving your profile. Please try again shortly.';
      default:
        return 'Unable to complete request (HTTP $statusCode).';
    }
  }
}
