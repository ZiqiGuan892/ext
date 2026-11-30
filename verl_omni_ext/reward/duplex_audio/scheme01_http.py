"""Portable RL HTTP client only. Scoring backend is intentionally not included."""

from dataclasses import asdict
import hashlib
from http.client import IncompleteRead
import random
import json
import time
import math
from urllib import request, error

from .reward_plugin import RewardOutput
from .reward_availability import ScoringUnavailable, ScoringTimeout


def validate_reward(value, sample):
    mode = sample.context.get('reward_contract')
    from .scheme01_c import CONTRACT as C_CONTRACT, valid_reward as valid_c_reward
    if mode == C_CONTRACT:
        if not valid_c_reward(value):
            raise ValueError('[Reward] Reward outside C contract')
        return
    from .scheme01_b02 import CONTRACT as B02_CONTRACT, valid_reward
    if mode == B02_CONTRACT:
        if not valid_reward(value):
            raise ValueError('[Reward] Reward outside b02 contract')
        return
    from .scheme01_b1 import CONTRACT, BEHAVIOR_CONTRACT
    if mode not in (None, CONTRACT, BEHAVIOR_CONTRACT):
        raise ValueError('[Reward] Unknown reward contract')
    valid = type(value) in (int, float) and math.isfinite(value)
    valid = valid and (value in (0, 1) if mode != CONTRACT else value == 0 or 1 <= value <= 1.5)
    if not valid:
        raise ValueError('[Reward] Reward outside its declared contract')

MAX_BODY = 8 * 1024 * 1024

def request_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()

def rpc(url, token, path, payload=None, timeout=20):
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    req = request.Request(url.rstrip('/') + path, data=data,
        headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    # The configured endpoint is private; never send its token through an ambient proxy.
    opener = request.build_opener(request.ProxyHandler({}))
    try:
        response = opener.open(req, timeout=timeout)
    except error.HTTPError as exc:
        response = exc
    with response:
        value = json.loads(response.read(MAX_BODY + 1))
        return response.status, value

def submit(sample, config, timeout=900):
    token = config['token']
    payload = dict(run_id=config['run_id'], sample=asdict(sample))
    key = request_key(payload)
    deadline = time.monotonic() + timeout
    transport_failures = 0
    while time.monotonic() < deadline:
        try:
            status, result = rpc(config['url'], token, '/v1/score', payload,
                                timeout=min(20, max(.1, deadline-time.monotonic())))
        except (error.URLError, TimeoutError, ConnectionError, IncompleteRead):
            # Includes RemoteDisconnected (ConnectionResetError subclass). The
            # server may have accepted/scored it: retry the identical content ID.
            # Bound and jitter reconnects so a shared tunnel can recover.
            transport_failures += 1
            delay = random.uniform(.8, 1.2) * min(10, 2 ** min(transport_failures - 1, 4))
            time.sleep(min(delay, max(0, deadline-time.monotonic())))
            continue
        transport_failures = 0
        if status in (200, 202):
            if result.get('run_id') != config['run_id'] or result.get('request_id') != key:
                raise ValueError('[Reward] HTTP scoring response identity mismatch')
            if status == 200 and result.get('status') == 'passed':
                validate_reward(result.get('reward'), sample)
                if sample.context.get('reward_contract') != result['diagnostics'].get('reward_contract'):
                    raise ValueError('[Reward] HTTP scoring contract mismatch')
                return RewardOutput(result['reward'], dict(result['diagnostics'],
                    http_request_id=key, scoring_attempts=result.get('scoring_attempts',1)))
            if status == 202 and result.get('status') == 'pending':
                time.sleep(min(1, max(0, deadline-time.monotonic())))
                continue
        if status == 429:
            time.sleep(min(1, max(0, deadline-time.monotonic())))
            continue
        if status == 422 and result.get('status') == 'unavailable' and result.get('failure_reason') in (
                'judge_unavailable', 'judge_transport_unavailable', 'quality_unavailable'):
            if result.get('run_id') != config['run_id'] or result.get('request_id') != key:
                raise ValueError('[Reward] HTTP scoring response identity mismatch')
            raise ScoringUnavailable(result['failure_reason'], request_id=key)
        raise RuntimeError('[Reward] HTTP reward unavailable: ' + result.get('error_type', str(status)))
    raise ScoringTimeout('[Reward] HTTP scoring timed out; request retained, no zero substitution', request_id=key)
