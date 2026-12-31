"""Offline verification of optional timing and the redacted baseline report."""
import json
from unittest.mock import patch

import pytest

from island_baseline import distribution, summarize
from obsyc.agent import client_events as events, fishing_stats, harvest_stats


@pytest.mark.parametrize('scene', ['fish', 'insect', 'shore'])
def test_only_successful_commits_carry_private_timing(scene, tmp_path, monkeypatch):
    monkeypatch.setenv('PI_OBSYC_ACCOUNT_REF_KEY', 'synthetic')
    monkeypatch.setenv('PI_OBSYC_FISHING_STATS', '1')
    monkeypatch.setattr(events, 'ISLAND_TIMING', True)
    if scene == 'fish':
        module = fishing_stats
        tracker = fishing_stats.FishingSessionTracker('coastal', root=tmp_path)
    else:
        module = harvest_stats
        tracker = harvest_stats.HarvestSessionTracker(scene, root=tmp_path)
    with patch.object(events, '_write_event_line') as send:
        with patch.object(module, 'write_json', side_effect=OSError):
            tracker.record_catch('secret-species', timing=(1000, 2000))
        send.assert_not_called()
        assert tracker.flush(force=True)
        line = send.call_args.args[0]
        assert 'secret-species' not in line
        timing = json.loads(line.removeprefix(events.HARVEST_SESSION_EVENT_PREFIX))['timing']
        assert (timing['recognition_us'], timing['confirmed_us']) == (1000, 2000)
        assert timing['sent_us'] >= timing['written_us'] > 2000
        assert tracker.flush(force=True)
        assert json.loads(send.call_args.args[0].removeprefix(events.HARVEST_SESSION_EVENT_PREFIX))['timing']['confirmed_us'] is None
        monkeypatch.setattr(events, 'ISLAND_TIMING', False)
        assert tracker.finish()
        assert tracker.committed is not None
        assert 'timing' not in send.call_args.args[0] and 'timing' not in tracker.committed


def test_report_does_not_cross_sessions_or_conflate_unobserved_frames(tmp_path):
    def row(source, stage, session, at):
        return dict(source=source, stage=stage, at_us=at, revision=1, session=session, dropped=0)
    rows = [row('island', 'commit', 'private-a', 5000),
            row('island', 'frame', 'private-b', 8000),
            dict(row('host', 'receive', 'private-a', 4000), timing=dict(
                recognition_us=1000, confirmed_us=2000, written_us=3500, sent_us=3600)),
            dict(row('host', 'receive', 'private-b', 6000), dropped=2),
            row('host', 'duplicate', 'private-a', 9000),
            row('private-invalid', 'read', 'private-b', 10000)]
    path = tmp_path / 'trace.jsonl'
    path.write_text('\n'.join(map(json.dumps, rows)) + '\n{', encoding='utf-8')
    report = summarize(path)
    assert 'private' not in json.dumps(report)
    assert report['counts']['host.duplicate'] == 1 and report['dropped'] == 2
    assert report['invalid_rows_or_deltas'] == 2 and report['received_without_commit'] == 1
    assert report['timings_ms']['confirmed_to_commit']['p95'] == 3
    assert report['timings_ms']['recognition_to_confirmed']['p95'] == 1
    assert report['timings_ms']['confirmed_to_frame'] is None
    metrics = distribution(list(range(1, 21)))
    assert metrics is not None and metrics['p95'] == 19


@pytest.mark.parametrize('mode', ['coastal', 'bazaar_bridge'])
def test_sync_attributes_earliest_pending_confirmation_after_rollover(mode, tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    from obsyc.agent.daily.clock import SERVER_TIMEZONE

    monkeypatch.setenv('PI_OBSYC_ACCOUNT_REF_KEY', 'test')
    monkeypatch.setenv('PI_OBSYC_FISHING_STATS', '1')
    monkeypatch.setattr(events, 'ISLAND_TIMING', True)
    before = datetime(2026, 12, 20, 5, 59, 59, tzinfo=SERVER_TIMEZONE)
    with patch.object(events, '_write_event_line') as send, patch.object(
        fishing_stats.FishingSessionTracker, '_now_dt', return_value=before
    ) as clock:
        tracker = fishing_stats.FishingSessionTracker(mode, root=tmp_path)
        tracker.sync(catches=1, timing=(10, 20))
        with patch.object(fishing_stats, 'write_json', side_effect=OSError):
            assert not tracker.flush(force=True)
        tracker.sync(catches=2, timing=(30, 40))
        assert tracker.flush(force=True)
        clock.return_value += timedelta(seconds=2)
        tracker.sync(catches=3, timing=(50, 60))
        assert tracker.flush(force=True)
        messages = [json.loads(call.args[0].removeprefix(events.HARVEST_SESSION_EVENT_PREFIX))
                    for call in send.call_args_list]
    assert [m['timing']['confirmed_us'] for m in messages] == [20, None, 60]
    assert [m['data']['revision'] for m in messages] == [1, 2, 1]


def test_lifecycle_boundaries_and_pooled_notifications(tmp_path):
    from island_baseline import aggregate

    def row(stage, rev, at):
        return dict(source='host' if stage in ('receive', 'shutdown') else 'island', stage=stage,
                    at_us=at, session='private', revision=rev, dropped=0)
    rows = [row('create', 0, 1), row('commit', 100, 10), row('frame', 100, 210),
            row('receive', 101, 300), row('commit', 101, 400), row('frame', 101, 500),
            row('receive', 102, 600), row('commit', 102, 700), row('destroy', 0, 800),
            row('create', 0, 1000), row('commit', 102, 2000), row('frame', 102, 2300),
            row('commit', 105, 3000), row('frame', 105, 3100), row('shutdown', 0, 3200)]
    path = tmp_path / 'sample.jsonl'
    path.write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
    result = aggregate([path, path])
    assert result['runs'][0]['clean_shutdown']
    assert result['runs'][0]['commits_without_frame'] == 1
    assert result['pooled_ms']['commit_to_frame'] == {'n': 2, 'p50': .1, 'p95': .1, 'max': .1}
    assert result['pooled_ms']['all_commits_to_frame']['n'] == 8
    assert result['pooled_ms']['all_commits_to_frame']['max'] == .3


def test_partial_process_tree_does_not_look_like_a_valid_total(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock
    from island_baseline import sample_tree

    monkeypatch.setitem(sys.modules, 'psutil', SimpleNamespace(AccessDenied=PermissionError, NoSuchProcess=ProcessLookupError))
    root = Mock(pid=1)
    child = Mock(pid=2)
    root.children.return_value = [child]
    root.oneshot.return_value = child.oneshot.return_value = nullcontext()
    root.memory_info.return_value.private = 1024
    root.cpu_times.return_value = SimpleNamespace(user=1, system=1)
    root.num_handles.return_value = 1
    root.num_ctx_switches.return_value = SimpleNamespace(voluntary=1, involuntary=1)
    child.memory_info.side_effect = PermissionError
    gpu = Mock()
    gpu.sample.return_value = {'dedicated_mib': 10}
    sample = sample_tree(root, gpu)
    assert (sample['processes'], sample['sampled'], sample['failed']) == (2, 1, 1)
    assert sample['private_mib'] is sample['handles'] is sample['dedicated_mib'] is None


def test_native_comparison_alternates_hosts(tmp_path, monkeypatch):
    import island_baseline

    order = []

    def run(exe, directory, seconds, *, ledger_only):
        order.append(ledger_only)
        return {'samples': [], 'timings': {'host_ready_ms': 4.0},
                'ledger_checks': [{'visible': True, 'active': True, 'revision': 1,
                                   'seq': 1, 'values': ['1', '2', '3', '4']}]}

    monkeypatch.setattr(island_baseline, 'run', run)
    result = island_baseline.compare_native(tmp_path / 'host', tmp_path, 1, 2)
    assert order == [True, False, False, True]
    assert set(result) == {'ledger', 'rust'}


def test_rust_replay_requires_exact_draw_sequence():
    from island_baseline import validate_draws

    draws = [1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 10]
    validate_draws([{'draws': value} for value in draws], 3)
    for index, drift in [(1, 1), (3, 1), (8, -1), (10, -1)]:
        invalid = draws.copy()
        invalid[index] += drift
        with pytest.raises(RuntimeError, match='unexpected native submissions'):
            validate_draws([{'draws': value} for value in invalid], 3)
    with pytest.raises(RuntimeError):
        validate_draws([], 3)


def test_replay_checks_each_visible_kpi_and_revision():
    from island_baseline import validate_values

    frame = dict(active=True, visible=True, revision=100, seq=1,
                 values=['100条', '100.0/时', '100.0/时', '≈2,022'])
    hidden = dict(active=True, visible=False, revision=0, seq=2)
    validate_values([frame, hidden], [dict(frame), dict(hidden, values=[])])
    for i in range(4):
        changed = frame['values'].copy()
        changed[i] = '—'
        with pytest.raises(RuntimeError, match='KPI mismatch'):
            validate_values([frame], [dict(frame, values=changed)])
    with pytest.raises(RuntimeError, match='state mismatch'):
        validate_values([frame], [dict(frame, revision=99)])
    with pytest.raises(RuntimeError, match='missing'):
        validate_values([frame], [])
