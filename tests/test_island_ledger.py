"""Regression tests at the boundary between resident observations and durable statistics."""
import json
from unittest.mock import patch

import pytest

from obsyc.agent import fishing_stats, harvest_stats
from obsyc.agent.action.assist.harvest_ledgers import ResidentHarvestCoordinator
from obsyc.agent.action.assist.harvest_vision import CreatureCatchObservation


@pytest.fixture(autouse=True)
def isolated_run(monkeypatch):
    monkeypatch.delenv('PI_OBSYC_RUN_PLAN', raising=False)
    monkeypatch.setenv('PI_OBSYC_FISHING_STATS', '1')


def sessions(root, scene, account='default'):
    path = fishing_stats.stats_path if scene == 'fish' else harvest_stats.harvest_stats_path
    doc = json.loads(path(root, account).read_text(encoding='utf-8'))
    assert doc['schema_version'] == 1
    ledger = doc if scene == 'fish' else doc['kinds'][scene]
    return [entry for day in ledger['days'].values() for entry in day['sessions']]


def test_island_only_publishes_successful_writes(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    obs = CreatureCatchObservation('蝴蝶', 'insect', 'purple')
    upgrade = CreatureCatchObservation('蝴蝶', 'insect', 'purple', is_new=True)
    with patch('obsyc.agent.debug_hud._send_packet') as send:
        with patch.object(harvest_stats, 'write_json', side_effect=OSError):
            coord._apply_observation(None, obs, None)
        assert send.call_args.args[0]['sessionId'] == 'empty'
        assert not send.call_args.args[0]['caught']
        assert not harvest_stats.harvest_stats_path(tmp_path).exists()
        coord._apply_observation(None, obs, None)
        packet = send.call_args.args[0]
        assert packet['catches'] == 2 and packet['revision'] == 1
        with patch.object(harvest_stats, 'write_json', side_effect=OSError):
            coord._apply_observation(None, obs, None)
            coord._apply_observation(None, upgrade, None, mode='upgrade')
            coord.activity('insect')
            coord.retry_activity(coord._retry_at)
        assert send.call_count == 6
        for call in send.call_args_list[2:]:
            assert call.args[0]['catches'] == 2
            assert call.args[0]['discoveries'] == 0
            assert call.args[0]['revision'] == 1
        coord.finish_all()
        [entry] = sessions(tmp_path, 'insect')
        assert (entry['catches'], entry['new_catches'], entry['revision']) == (3, 1, 2)


@pytest.mark.parametrize('scene', ['fish', 'shore', 'insect'])
def test_commits_are_scoped_to_host_run(tmp_path, monkeypatch, scene):
    trackers = []
    for run in ('a', 'b'):
        monkeypatch.setenv('PI_OBSYC_RUN_PLAN', json.dumps({'schema_version': 1, 'id': run}))
        coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
        tracker = (coord._ensure_fishing_tracker(None) if scene == 'fish'
                   else coord._ensure_harvest_tracker(scene, None))
        tracker.record_catch('test')
        trackers.append(tracker)
    assert [s['status'] for s in sessions(tmp_path, scene)] == ['running', 'running']
    assert trackers[0].finish(meta={' obsyc_run_id ': 'forged'})
    entries = sessions(tmp_path, scene)
    assert [(e['meta']['obsyc_run_id'], e['status'], e['revision']) for e in entries] == [
        ('a', 'completed', 2), ('b', 'running', 1),
    ]


@pytest.mark.parametrize('scene', ['fish', 'shore'])
def test_failed_finish_can_be_retried_without_advancing_revision(tmp_path, scene):
    if scene == 'fish':
        tracker = fishing_stats.FishingSessionTracker('coastal', root=tmp_path)
        module = fishing_stats
    else:
        tracker = harvest_stats.HarvestSessionTracker('shore', root=tmp_path)
        module = harvest_stats
    tracker.record_catch('test')
    with patch.object(module, 'write_json', side_effect=OSError):
        assert not tracker.finish()
    assert tracker.committed == sessions(tmp_path, scene)[0]
    assert tracker.finish()
    assert not tracker.finish()
    [entry] = sessions(tmp_path, scene)
    assert tracker.committed == entry
    assert (entry['revision'], entry['status'], entry['catches']) == (2, 'completed', 1)


def test_idle_follows_final_writes(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    coord._ensure_harvest_tracker('shore', None).record_catch('椰子螺')
    at_idle = []
    with patch('obsyc.agent.debug_hud._send_packet', side_effect=lambda packet, **kw:
               at_idle.append(sessions(tmp_path, 'shore')[0]['status'])):
        coord.finish_all()
    assert at_idle and set(at_idle) == {'completed'}


@pytest.mark.parametrize('kind', ['fish', 'insect'])
def test_upgrade_does_not_open_session_after_account_or_day_change(tmp_path, kind):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    obs = CreatureCatchObservation('test', kind, 'normal', is_new=True)
    with patch('obsyc.agent.debug_hud._send_packet') as send, patch.object(
        coord, 'resolve_account_key', side_effect=['CN:100000001', 'CN:100000002', 'CN:100000001']
    ):
        coord._apply_observation(None, obs, None)
        send.reset_mock()
        coord._apply_observation(None, obs, None, mode='upgrade')
        with patch('obsyc.agent.action.assist.harvest_ledgers.server_day_key', return_value='2099-01-01'):
            coord._apply_observation(None, obs, None, mode='upgrade')
        send.assert_not_called()
    assert sessions(tmp_path, kind, 'CN:100000001')[0]['status'] == 'running'
    assert not list(tmp_path.rglob('100000002.json'))


@pytest.mark.parametrize('kind', ['fish', 'insect', 'shore'])
def test_late_dialogue_amends_only_the_bound_closed_session(tmp_path, kind):
    from dataclasses import replace
    from obsyc.agent.action.assist.harvest_vision import _RecentCatchRecord

    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    first, second = 'CN:100000001', 'CN:100000002'
    old = CreatureCatchObservation('test', kind, 'normal', origin=_RecentCatchRecord(1, kind, 'test'))
    with patch('obsyc.agent.debug_hud._send_packet') as send, patch.object(
        coord, 'resolve_account_key', side_effect=[first, second, second, second]
    ):
        coord._apply_observation(None, old, None)
        coord._apply_observation(None, replace(old, origin=None), None)
        [before] = sessions(tmp_path, kind, first)
        [current] = sessions(tmp_path, kind, second)
        send.reset_mock()
        coord._apply_observation(None, replace(old, is_radiant=True), None, mode='upgrade')
        [after] = sessions(tmp_path, kind, first)
        assert after['status'] == 'completed' and after['ended_at'] == before['ended_at']
        assert after['revision'] == before['revision'] + 1
        assert after['catches'] == after['radiant_catches'] == 1
        assert sessions(tmp_path, kind, second) == [current]
        path = fishing_stats.stats_path if kind == 'fish' else harvest_stats.harvest_stats_path
        cleared = path(tmp_path, first)
        cleared.unlink()
        coord._apply_observation(None, replace(old, is_new=True), None, mode='upgrade')
        assert not cleared.exists()
        send.assert_not_called()


@pytest.mark.parametrize('scene', ['fish', 'shore'])
def test_existing_session_without_revision_starts_at_one(tmp_path, scene):
    if scene == 'fish':
        tracker = fishing_stats.FishingSessionTracker('coastal', root=tmp_path)
        path = fishing_stats.stats_path(tmp_path)
    else:
        tracker = harvest_stats.HarvestSessionTracker('shore', root=tmp_path)
        path = harvest_stats.harvest_stats_path(tmp_path)
    tracker.record_catch('test')
    doc = json.loads(path.read_text(encoding='utf-8'))
    ledger = doc if scene == 'fish' else doc['kinds'][scene]
    del ledger['days'][tracker.day_key]['sessions'][0]['revision']
    path.write_text(json.dumps(doc), encoding='utf-8')
    # Simulate an old writer without a live tracker's revision floor.
    args = dict(root=tmp_path, session_id=tracker.session_id, day_key=tracker.day_key,
                started_at=tracker.started_at, catches=1)
    if scene == 'fish':
        assert fishing_stats.upsert_fishing_session(mode='coastal', **args)
    else:
        assert harvest_stats.upsert_harvest_session(kind='shore', **args)
    [entry] = sessions(tmp_path, scene)
    assert entry['revision'] == 1 and entry['catches'] == 1


def test_change_seen_in_another_scene_retires_old_tracker(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    obs = CreatureCatchObservation('蝴蝶', 'insect', 'purple')
    with patch('obsyc.agent.debug_hud._send_packet'), patch.object(
        coord, 'resolve_account_key', side_effect=['CN:100000001', 'CN:100000002', None]
    ):
        coord._apply_observation(None, obs, None)
        coord._apply_observation(None, CreatureCatchObservation('椰子螺', 'shore', 'gold'), None)
        coord._apply_observation(None, obs, None)
    [old] = sessions(tmp_path, 'insect', 'CN:100000001')
    [new] = sessions(tmp_path, 'insect', 'CN:100000002')
    assert old['status'] == 'completed' and old['catches'] == new['catches'] == 1


def test_stop_reports_failed_write_and_still_settles_other_scenes(tmp_path):
    log = []
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path, log_fn=log.append)
    shore = coord._ensure_harvest_tracker('shore', None)
    shore.record_catch('椰子螺')
    coord._ensure_harvest_tracker('insect', None).record_catch('蝴蝶')
    with patch.object(shore, 'finish', return_value=False) as failed, patch(
        'obsyc.agent.debug_hud._send_packet'
    ) as send:
        coord.finish_all()
        failed.assert_called_once()
        assert send.call_args.args[0]['scene'] == 'idle'
    assert len(log) == 1 and '最终写入' in log[0]
    assert sessions(tmp_path, 'shore')[0]['status'] == 'running'
    assert sessions(tmp_path, 'insect')[0]['status'] == 'completed'


def test_retry_drops_superseded_commit(tmp_path):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    with patch('obsyc.agent.debug_hud._send_packet') as send:
        tracker = coord._ensure_harvest_tracker('shore', None)
        tracker.record_catch('椰子螺')
        coord.activity('shore')
        tracker.record_catch('椰子螺')
        coord.retry_activity(coord._retry_at)
        send.assert_called_once()
        coord.activity('shore')
        assert send.call_args.args[0]['revision'] == 2


def bound_toast(kind):
    from obsyc.agent.action.assist.harvest_vision import _RecentCatchRecord

    return CreatureCatchObservation('test', kind, 'normal', origin=_RecentCatchRecord(1, kind, 'test'))


@pytest.mark.parametrize('kind', ['fish', 'insect', 'shore'])
def test_bound_upgrade_follows_migration_of_default(tmp_path, kind):
    from dataclasses import replace

    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    old = bound_toast(kind)
    account = 'CN:100000003'
    with patch('obsyc.agent.debug_hud._send_packet') as send, patch.object(
        coord, 'resolve_account_key', side_effect=[None, account, account]
    ):
        coord._apply_observation(None, old, None)
        coord._apply_observation(None, replace(old, name='another', origin=None), None)
        before, current = sessions(tmp_path, kind, account)
        send.reset_mock()
        coord._apply_observation(None, replace(old, is_new=True), None, mode='upgrade')
        amended, unchanged = sessions(tmp_path, kind, account)
        assert amended['new_catches'] == 1 and amended['revision'] == before['revision'] + 1
        assert unchanged == current and amended['status'] == 'completed'
        assert not list(tmp_path.rglob('default.json'))
        send.assert_not_called()


@pytest.mark.parametrize('rotate_during_write', [False, True])
def test_fish_upgrade_across_six_targets_the_actual_catch_day(tmp_path, rotate_during_write):
    from dataclasses import replace
    from datetime import datetime, timedelta, timezone

    reset = datetime(2026, 12, 15, 6, tzinfo=timezone(timedelta(hours=8)))
    before, after = reset - timedelta(seconds=1), reset + timedelta(seconds=1)
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    old = bound_toast('fish')
    day = 'obsyc.agent.action.assist.harvest_ledgers.server_day_key'
    with patch(day, return_value='2026-12-14'), patch('obsyc.agent.debug_hud._send_packet'), patch.object(
        fishing_stats.FishingSessionTracker, '_now_dt', return_value=before
    ):
        tracker = coord._ensure_fishing_tracker(None)
        times = iter([before])
        with patch.object(tracker, '_now_dt', side_effect=lambda: next(times, after if rotate_during_write else before)):
            coord._apply_observation(None, old, None)
    [initial] = sessions(tmp_path, 'fish')
    assert old.origin.session_id == initial['session_id']
    with patch(day, return_value='2026-12-15'), patch.object(tracker, '_now_dt', return_value=after):
        coord._apply_observation(None, replace(old, is_radiant=True), None, mode='upgrade')
    [entry] = sessions(tmp_path, 'fish')
    assert entry['radiant_catches'] == entry['catches'] == 1
    assert entry['status'] == 'completed' and entry['ended_at'].startswith('2026-12-15T06:00:00')
    assert '06' not in entry['hourly']


def test_closed_upgrade_retries_without_another_dialogue(tmp_path):
    from dataclasses import replace
    from time import monotonic
    from obsyc.agent.action.assist.harvest_vision import DialogueHarvestEvent

    coord = ResidentHarvestCoordinator(harvest_stats_on=True, root=tmp_path)
    old = bound_toast('insect')
    first, second = 'CN:100000001', 'CN:100000002'
    event = DialogueHarvestEvent('upgrade', replace(old, is_radiant=True))
    with patch('obsyc.agent.debug_hud._send_packet'), patch.object(
        coord, 'resolve_account_key', side_effect=[first, second, second]
    ):
        coord._apply_observation(None, old, None)
        coord._apply_observation(None, replace(old, name='other', origin=None), None)
        [before] = sessions(tmp_path, 'insect', first)
        with patch.object(coord.watcher, 'observe_dialogue', return_value=event), patch.object(
            harvest_stats, 'write_json', side_effect=OSError('transient')
        ):
            coord.observe_dialogue(None, None, monotonic())
        assert sessions(tmp_path, 'insect', first) == [before]
        coord.retry_activity(monotonic() + 3)
        coord.retry_activity(monotonic() + 6)
        [entry] = sessions(tmp_path, 'insect', first)
        assert entry['radiant_catches'] == 1 and entry['revision'] == before['revision'] + 1
        assert sessions(tmp_path, 'insect', second)[0]['radiant_catches'] == 0


def test_failed_empty_reel_settlement_is_reported(tmp_path):
    messages = []
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path, log_fn=messages.append)
    with patch('obsyc.agent.debug_hud._send_packet'), patch.object(fishing_stats, 'write_json', side_effect=OSError):
        coord.record_assist_fishing_reel(used_background=False)
        coord.record_assist_fishing_uncaught_reel(None, probe_frame=None, used_background=False, timed_out=True)
        coord.finish_all()
    assert len(messages) == 1 and '最终写入' in messages[0]


def test_retry_does_not_recreate_cleared_history(tmp_path):
    from dataclasses import replace
    from time import monotonic

    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    old = bound_toast('shore')
    with patch('obsyc.agent.debug_hud._send_packet'):
        coord._apply_observation(None, old, None)
        coord.finish_all()
        with patch.object(harvest_stats, 'write_json', side_effect=OSError):
            coord._apply_observation(None, replace(old, is_new=True), None, mode='upgrade')
        path = harvest_stats.harvest_stats_path(tmp_path)
        path.unlink()
        coord.retry_activity(monotonic() + 3)
        assert not path.exists()
        assert not coord._pending_upgrades


def test_rollover_settlement_failure_retries_bound_dialogue(tmp_path):
    from dataclasses import replace
    from time import monotonic

    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    old = bound_toast('insect')
    with patch('obsyc.agent.debug_hud._send_packet') as send:
        coord._apply_observation(None, old, None)
        send.reset_mock()
        with patch('obsyc.agent.action.assist.harvest_ledgers.server_day_key', return_value='2099-01-01'):
            with patch.object(harvest_stats, 'write_json', side_effect=OSError):
                coord._apply_observation(None, replace(old, is_radiant=True), None, mode='upgrade')
            assert sessions(tmp_path, 'insect')[0]['status'] == 'running'
            coord.retry_activity(monotonic() + 3)
        [entry] = sessions(tmp_path, 'insect')
        assert entry['status'] == 'completed' and entry['radiant_catches'] == 1
        send.assert_not_called()


@pytest.mark.parametrize('scene', ['fish', 'shore'])
def test_failed_switch_close_is_retried_after_new_tracker_starts(tmp_path, scene):
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    old_account = 'CN:100000001'
    new_account = 'CN:100000002'
    if scene == 'fish':
        old = coord._ensure_fishing_tracker(old_account)
        old.record_catch('旧鱼')
        module = fishing_stats
    else:
        old = coord._ensure_harvest_tracker(scene, old_account)
        old.record_catch('旧生物')
        module = harvest_stats

    with patch.object(module, 'write_json', side_effect=OSError('temporary')):
        if scene == 'fish':
            current = coord._ensure_fishing_tracker(new_account)
        else:
            current = coord._ensure_harvest_tracker(scene, new_account)
    assert current.account_key == new_account
    assert old in [item[0] for item in coord._pending_closes]
    assert sessions(tmp_path, scene, old_account)[0]['status'] == 'running'

    coord.retry_activity(10_000.0)
    assert not coord._pending_closes
    assert sessions(tmp_path, scene, old_account)[0]['status'] == 'completed'
    new_path = fishing_stats.stats_path(tmp_path, new_account) if scene == 'fish' else harvest_stats.harvest_stats_path(tmp_path, new_account)
    assert not new_path.exists()


@pytest.mark.parametrize('scene', ['fish', 'insect', 'shore'])
def test_finished_and_empty_trackers_never_consume_close_slots(tmp_path, scene):
    log = []
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path, log_fn=log.append)
    tracker = (coord._ensure_fishing_tracker(None) if scene == 'fish'
               else coord._ensure_harvest_tracker(scene, None))
    coord.finish_all()
    assert not coord._pending_closes
    tracker = (coord._ensure_fishing_tracker(None) if scene == 'fish'
               else coord._ensure_harvest_tracker(scene, None))
    tracker.record_catch('test')
    assert tracker.finish()
    coord.finish_all()
    assert not coord._pending_closes and not log
    assert sessions(tmp_path, scene)[0]['revision'] == 2


def test_stop_attempts_all_queued_closes_and_upgrades_once(tmp_path):
    from dataclasses import replace

    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    old = [bound_toast('insect'), bound_toast('shore')]
    with patch('obsyc.agent.debug_hud._send_packet'):
        for obs in old:
            coord._apply_observation(None, obs, None)
        with patch.object(harvest_stats, 'write_json', side_effect=OSError):
            for obs in old:
                coord._ensure_harvest_tracker(obs.kind, 'CN:100000002')
        assert len(coord._pending_closes) == 2
        for obs in old:
            coord._apply_upgrade(replace(obs, is_new=True), 'CN:100000002')
        coord.finish_all()
    assert not coord._pending_closes and not coord._pending_upgrades
    for obs in old:
        [row] = sessions(tmp_path, obs.kind)
        assert (row['status'], row['new_catches'], row['revision']) == ('completed', 1, 3)


@pytest.mark.parametrize('scene', ['fish', 'insect', 'shore'])
def test_pending_close_blocks_late_upgrade_until_success(tmp_path, scene):
    from dataclasses import replace
    from time import monotonic

    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    obs = bound_toast(scene)
    first, second = 'CN:100000002', 'CN:100000003'
    with patch('obsyc.agent.debug_hud._send_packet'), patch.object(coord, 'resolve_account_key', return_value=first):
        coord._apply_observation(None, obs, None)
    old = coord._tracker_for(scene)
    with patch.object(old, 'finish', return_value=False) as failed:
        new = (coord._ensure_fishing_tracker(second) if scene == 'fish'
               else coord._ensure_harvest_tracker(scene, second))
        new.record_catch('test')
        coord._apply_upgrade(replace(obs, is_radiant=True), second)
        coord.retry_activity(monotonic() + 5)
        assert len(coord._pending_upgrades) == len(coord._pending_closes) == 1
        assert failed.call_count == 2
    coord.retry_activity(monotonic() + 10)
    coord.finish_all()
    assert not coord._pending_upgrades and not coord._pending_closes
    [closed] = sessions(tmp_path, scene, first)
    assert (closed['status'], closed['radiant_catches'], closed['revision']) == ('completed', 1, 3)
    assert sessions(tmp_path, scene, second)[0]['radiant_catches'] == 0


def test_stop_one_pass_does_not_starve_next_close_on_persistent_failure(tmp_path):
    log = []
    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path, log_fn=log.append)
    a, b = [harvest_stats.HarvestSessionTracker(kind, root=tmp_path) for kind in ('shore', 'insect')]
    for tracker in (a, b):
        tracker.record_catch('test')
        coord._queue_close(tracker, {})
    with patch.object(a, 'finish', return_value=False) as fail:
        coord.finish_all()
    fail.assert_called_once()
    assert len(coord._pending_closes) == 1 and coord._pending_closes[0][0] is a
    assert sessions(tmp_path, 'insect')[0]['status'] == 'completed'
    assert any('最终写入' in line for line in log)
    with patch.object(a, 'finish', side_effect=ValueError('invalid')):
        coord.retry_activity(float('inf'))
    assert not coord._pending_closes


@pytest.mark.parametrize('scene', ['fish', 'shore', 'insect'])
def test_first_failed_default_write_then_direct_binding_keeps_dialogue_owner(tmp_path, scene):
    from dataclasses import replace

    coord = ResidentHarvestCoordinator(harvest_stats_on=True, root=tmp_path)
    obs = bound_toast(scene)
    coord.watcher._recent_catches.append(obs.origin)
    account = 'CN:100000003'
    module = fishing_stats if scene == 'fish' else harvest_stats
    with patch('obsyc.agent.debug_hud._send_packet'), patch.object(
        coord, 'resolve_account_key', side_effect=[None, account]
    ):
        with patch.object(module, 'write_json', side_effect=OSError):
            coord._apply_observation(None, obs, None)
        coord._apply_observation(None, replace(obs, name='second', origin=None), None)
        coord.finish_all()
        coord._apply_upgrade(replace(obs, is_new=True), account)
    [row] = sessions(tmp_path, scene, account)
    assert (row['catches'], row['new_catches'], row['status']) == (2, 1, 'completed')
    assert not list(tmp_path.rglob('default.json'))


def test_dialogue_retires_fishing_once_with_latest_reel_progress(tmp_path):
    from dataclasses import replace

    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    old = bound_toast('fish')
    with patch('obsyc.agent.debug_hud._send_packet'):
        coord._apply_observation(None, old, None)
        coord.record_assist_fishing_reel(used_background=True)
        coord.fishing_timeouts = 1
        with patch('obsyc.agent.action.assist.harvest_ledgers.server_day_key', return_value='2099-01-01'):
            coord._apply_upgrade(replace(old, is_new=True), None)
        assert coord.fishing_tracker is None and coord.session_reels == coord.bg_reels == 0
        coord.finish_all()
    [entry] = sessions(tmp_path, 'fish')
    assert (entry['casts'], entry['timeouts'], entry['meta']['background_reels']) == (1, 1, 1)
    assert entry['status'] == 'completed' and entry['revision'] == 3
    assert not coord._pending_closes


def test_delayed_upgrade_survives_interrupted_old_day_and_stop(tmp_path):
    from dataclasses import replace
    from datetime import datetime, timedelta
    from obsyc.agent.daily.clock import SERVER_TIMEZONE

    coord = ResidentHarvestCoordinator(harvest_stats_on=False, root=tmp_path)
    obs = bound_toast('fish')
    before = datetime(2026, 12, 20, 5, 59, 59, tzinfo=SERVER_TIMEZONE)
    with patch('obsyc.agent.debug_hud._send_packet'), patch.object(
        fishing_stats.FishingSessionTracker, '_now_dt', return_value=before
    ) as clock, patch('obsyc.agent.action.assist.harvest_ledgers.server_day_key', return_value='2026-12-19') as day:
        coord._apply_observation(None, obs, None)
        clock.return_value = before + timedelta(seconds=2)
        day.return_value = '2026-12-20'
        with patch.object(fishing_stats, 'write_json', side_effect=OSError):
            current = coord._ensure_fishing_tracker(None)
        current.record_catch('test')
        assert sessions(tmp_path, 'fish')[0]['status'] == 'interrupted'
        coord._apply_upgrade(replace(obs, is_new=True), None)
        coord.finish_all()
    old, new = sessions(tmp_path, 'fish')
    assert old['status'] == new['status'] == 'completed'
    assert old['new_catches'] == 1 and new['new_catches'] == 0
    assert old['catches'] == new['catches'] == 1
    assert not coord._pending_closes and not coord._pending_upgrades
