"""Contract shared with the Rust stdout reader; no game or live transport required."""
from datetime import datetime, timedelta
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from obsyc.agent import client_events as events, fishing_stats, harvest_stats
from obsyc.agent.daily.clock import SERVER_TIMEZONE


@pytest.fixture
def lines(monkeypatch):
    monkeypatch.setenv('PI_OBSYC_ACCOUNT_REF_KEY', 'test-run-only')
    monkeypatch.setenv('PI_OBSYC_FISHING_STATS', '1')
    messages = []

    def capture(line):
        assert line.startswith(events.HARVEST_SESSION_EVENT_PREFIX)
        encoded = line.removeprefix(events.HARVEST_SESSION_EVENT_PREFIX)
        assert len(encoded.encode()) <= 2048
        messages.append(json.loads(encoded))

    monkeypatch.setattr(events, '_write_event_line', capture)
    return messages


def test_python_and_rust_share_wire_fixture(lines, monkeypatch):
    expected = json.loads((Path(__file__).parent / 'fixtures/harvest_commit.json').read_text(encoding='utf-8'))
    entry = dict(expected['data']['stats'], session_id='coastal-0123456789', revision=101, status='running')
    entry.update(fish={'test': 3}, last_catch={'name': 'private OCR text'}, meta={'secret': 'never forward'})
    for _ in range(2):
        events.emit_harvest_session_committed(entry, account_key='default', day_key='2026-12-20')
    for message in lines:
        assert datetime.fromisoformat(message['occurred_at']).tzinfo is not None
        assert {**message, 'occurred_at': expected['occurred_at']} == expected
    assert len(lines) == 2
    monkeypatch.delenv('PI_OBSYC_ACCOUNT_REF_KEY')
    events.emit_harvest_session_committed(entry, account_key='default', day_key='2026-12-20')
    assert len(lines) == 2  # old host: no unrecognized stdout lines


@pytest.mark.parametrize('mode', ['coastal', 'bazaar_bridge', 'inland_lake', 'six_ponds', 'assist', 'spot', 'shore', 'insect'])
def test_commit_after_failure_and_terminal_status(tmp_path, lines, mode):
    if mode in ('insect', 'shore'):
        tracker = harvest_stats.HarvestSessionTracker(mode, root=tmp_path)
        module = harvest_stats
    else:
        tracker = fishing_stats.FishingSessionTracker(mode, root=tmp_path)
        module = fishing_stats
    with patch.object(module, 'write_json', side_effect=OSError):
        tracker.record_catch('test')
    assert lines == []
    assert tracker.flush(force=True)
    assert tracker.flush(force=True)
    assert tracker.upgrade_recent_catch('test', is_new=True)
    assert tracker.finish(status='stopped')
    assert not tracker.finish()
    data = [msg['data'] for msg in lines]
    assert [item['reason'] for item in data] == ['catch', 'progress', 'upgrade', 'finish']
    assert [item['revision'] for item in data] == [1, 2, 3, 4]
    assert all(item['session_id'].startswith(f'{mode}-') for item in data)
    assert all(item['scene'] == (mode if mode in ('shore', 'insect') else 'fish') for item in data)
    assert all(item['stats']['catches'] == 1 for item in data)
    assert data[-1]['stats']['new_catches'] == 1 and data[-1]['status'] == 'stopped'


@pytest.mark.parametrize('scene', ['fish', 'shore', 'insect'])
def test_failed_ledger_read_preserves_history_and_pending_catch(tmp_path, lines, scene):
    account = 'CN:100000003'
    path = (fishing_stats.stats_path if scene == 'fish' else harvest_stats.harvest_stats_path)(tmp_path, account)

    def new_session():
        if scene == 'fish':
            return fishing_stats.FishingSessionTracker('assist', root=tmp_path, account_key=account)
        return harvest_stats.HarvestSessionTracker(scene, root=tmp_path, account_key=account)

    previous = new_session()
    previous.record_catch('first')
    assert previous.finish()
    original = path.read_bytes()
    saved = json.loads(original)
    lines.clear()
    tracker = new_session()
    with patch.object(Path, 'read_text', side_effect=PermissionError):
        tracker.record_catch('second')
    assert path.read_bytes() == original
    damaged = json.loads(original)
    section = damaged if scene == 'fish' else damaged['kinds'][scene]
    section['days'][previous.day_key]['sessions'] = {'unrecognized': 1}
    for incompatible in (
        b'{"schema_version":',
        json.dumps(damaged).encode(),
        json.dumps({**saved, 'schema_version': 2}).encode(),
        json.dumps({**saved, 'account_key': 'CN:100000004'}).encode(),
        json.dumps({**saved, 'scope': 'harvest_stats' if scene == 'fish' else 'fishing_stats'}).encode(),
    ):
        path.write_bytes(incompatible)
        assert not tracker.flush(force=True)
        assert path.read_bytes() == incompatible
    assert not lines

    # Old V1 files may lack both identity fields and have a UTF-8 BOM.
    saved.pop('scope')
    saved.pop('account_key')
    path.write_text(json.dumps(saved), encoding='utf-8-sig')
    assert tracker.finish()
    assert [event['data']['revision'] for event in lines] == [1]
    doc = json.loads(path.read_bytes())
    ledger = doc if scene == 'fish' else doc['kinds'][scene]
    assert {s['session_id'] for day in ledger['days'].values() for s in day['sessions']} == {
        previous.session_id, tracker.session_id,
    }


@pytest.mark.parametrize('scene', ['fish', 'shore'])
def test_migration_keeps_both_files_when_the_destination_is_unreadable(tmp_path, lines, scene):
    account = 'CN:100000003'
    if scene == 'fish':
        tracker = fishing_stats.FishingSessionTracker('assist', root=tmp_path)
        path = fishing_stats.stats_path
        migrate = fishing_stats.try_migrate_legacy_default_ledger
    else:
        tracker = harvest_stats.HarvestSessionTracker(scene, root=tmp_path)
        path = harvest_stats.harvest_stats_path
        migrate = harvest_stats.try_migrate_legacy_default_harvest_ledger
    tracker.record_catch('first')
    assert tracker.finish()
    source, target = path(tmp_path), path(tmp_path, account)
    before = source.read_bytes()
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(b'{"schema_version":')
    assert not migrate(account, root=tmp_path)
    assert source.read_bytes() == before
    assert target.read_bytes() == b'{"schema_version":'
    target.unlink()
    assert migrate(account, root=tmp_path)
    assert not source.exists()
    assert json.loads(target.read_bytes())['legacy_sources'] == ['default']


@pytest.mark.parametrize('mode', ['coastal', 'shore', 'insect'])
def test_correction_requires_a_matching_catch_in_a_live_session(tmp_path, lines, mode):
    if mode == 'coastal':
        tracker = fishing_stats.FishingSessionTracker(mode, root=tmp_path)
    else:
        tracker = harvest_stats.HarvestSessionTracker(mode, root=tmp_path)
    owner = tracker.record_catch('first')
    assert owner == (lines[0]['data']['day_key'], lines[0]['data']['session_id'])
    assert not tracker.upgrade_recent_catch('other', is_radiant=True)
    assert tracker.finish()
    assert not tracker.upgrade_recent_catch('first', is_radiant=True)
    assert [event['data']['reason'] for event in lines] == ['catch', 'finish']
    assert lines[-1]['data']['stats']['radiant_catches'] == 0


@pytest.mark.parametrize('mode', ['coastal', 'shore', 'insect'])
def test_first_pending_timing_survives_write_retry_and_is_consumed_once(tmp_path, lines, mode):
    if mode == 'coastal':
        tracker = fishing_stats.FishingSessionTracker(mode, root=tmp_path)
        module = fishing_stats
    else:
        tracker = harvest_stats.HarvestSessionTracker(mode, root=tmp_path)
        module = harvest_stats
    with patch.object(events, 'trace_now', return_value=600):
        with patch.object(module, 'write_json', side_effect=OSError):
            tracker.record_catch('first', timing=(100, 200))
            tracker.record_catch('second', timing=(300, 400))
        assert not lines
        assert tracker.flush(force=True)
        assert tracker.finish()
    assert [event['data']['stats']['catches'] for event in lines] == [2, 2]
    assert [(t['recognition_us'], t['confirmed_us']) for t in
            (event['timing'] for event in lines)] == [(100, 200), (None, None)]


def test_sync_progress_actual_catch_and_rollover(tmp_path, lines, monkeypatch):
    monkeypatch.setattr(events, 'trace_now', lambda: 500)
    before = datetime(2026, 12, 20, 5, 59, 59, tzinfo=SERVER_TIMEZONE)
    with patch.object(fishing_stats.FishingSessionTracker, '_now_dt', return_value=before) as clock:
        tracker = fishing_stats.FishingSessionTracker('coastal', root=tmp_path)
        tracker.sync(casts=1)
        assert tracker.flush(force=True)
        tracker.sync(casts=2, catches=1, timing=(100, 200))
        assert tracker.flush(force=True)
        clock.return_value = before + timedelta(seconds=2)
        tracker.sync(casts=3, catches=2, timing=(300, 400))
        assert tracker.flush(force=True)
    data = [msg['data'] for msg in lines]
    assert [item['reason'] for item in data] == ['progress', 'catch', 'rollover', 'catch']
    assert data[2]['session_id'] == data[1]['session_id'] != data[3]['session_id']
    assert (data[2]['day_key'], data[3]['day_key']) == ('2026-12-19', '2026-12-20')
    assert data[3]['revision'] == 1
    assert [event['timing']['confirmed_us'] for event in lines] == [None, 200, None, 400]


@pytest.mark.parametrize('scene', ['fish', 'shore'])
def test_migrated_correction_uses_actual_owner_and_does_not_replay_on_closed_pipe(tmp_path, lines, scene):
    def new(account):
        if scene == 'fish':
            return fishing_stats.FishingSessionTracker('assist', root=tmp_path, account_key=account)
        return harvest_stats.HarvestSessionTracker('shore', root=tmp_path, account_key=account)

    old = new('default')
    old.record_catch('test')
    assert old.finish()
    current = new('CN:100000003')
    current.record_catch('other')
    args = dict(root=tmp_path, kind=scene, account_key='default', day_key=old.day_key,
                session_id=old.session_id, name='test')
    assert harvest_stats.amend_closed_catch(**args, is_new=True, is_radiant=False)
    correction = lines[-1]['data']
    assert correction['reason'] == 'correction' and correction['revision'] == 3
    assert correction['session_id'] == old.session_id and correction['status'] == 'completed'
    assert correction['account_ref'] == lines[-2]['data']['account_ref'] != lines[0]['data']['account_ref']
    assert '100000003' not in json.dumps(lines) and 'test-run-only' not in json.dumps(lines)
    with patch.object(events, '_write_event_line', side_effect=BrokenPipeError):
        assert harvest_stats.amend_closed_catch(**args, is_new=False, is_radiant=True)
        assert current.finish()
    assert current.committed['status'] == 'completed'


@pytest.mark.parametrize('scene', ['fish', 'shore', 'insect'])
@pytest.mark.parametrize('operation', ['clear', 'delete'])
def test_live_session_revision_survives_journal_reset(tmp_path, lines, scene, operation):
    account = 'CN:100000003'
    if scene == 'fish':
        tracker = fishing_stats.FishingSessionTracker('assist', root=tmp_path, account_key=account)
        path = fishing_stats.stats_path(tmp_path, account)
    else:
        tracker = harvest_stats.HarvestSessionTracker(scene, root=tmp_path, account_key=account)
        path = harvest_stats.harvest_stats_path(tmp_path, account)
    for _ in range(3):
        tracker.record_catch('test')
    if operation == 'delete':
        path.unlink()
    else:
        doc = json.loads(path.read_text(encoding='utf-8'))
        if scene == 'fish':
            doc = fishing_stats._blank_ledger(account)
        else:
            doc['kinds'][scene] = harvest_stats._blank_kind_ledger()
        path.write_text(json.dumps(doc), encoding='utf-8')
    tracker.record_catch('next')
    assert tracker.finish()
    assert [event['data']['revision'] for event in lines] == [1, 2, 3, 4, 5]
    assert len({event['event_id'] for event in lines}) == 5
    doc = json.loads(path.read_text(encoding='utf-8'))
    ledger = doc if scene == 'fish' else doc['kinds'][scene]
    [entry] = ledger['days'][tracker.day_key]['sessions']
    assert entry['revision'] == 5 and entry['status'] == 'completed'


@pytest.mark.parametrize('scene', ['fish', 'shore'])
@pytest.mark.parametrize('bad_key', [123, 'CN:100000004'])
def test_correction_uses_file_owner_not_untrusted_account_field(tmp_path, lines, scene, bad_key):
    account = 'CN:100000003'
    if scene == 'fish':
        tracker = fishing_stats.FishingSessionTracker('assist', root=tmp_path, account_key=account)
        path = fishing_stats.stats_path(tmp_path, account)
    else:
        tracker = harvest_stats.HarvestSessionTracker(scene, root=tmp_path, account_key=account)
        path = harvest_stats.harvest_stats_path(tmp_path, account)
    tracker.record_catch('test')
    assert tracker.finish()
    doc = json.loads(path.read_text(encoding='utf-8'))
    doc['account_key'] = bad_key
    path.write_text(json.dumps(doc), encoding='utf-8')
    assert harvest_stats.amend_closed_catch(root=tmp_path, kind=scene, account_key=account,
        day_key=tracker.day_key, session_id=tracker.session_id, name='test', is_radiant=True, is_new=False)
    assert [event['data']['revision'] for event in lines] == [1, 2, 3]
    assert lines[-1]['data']['account_ref'] == lines[0]['data']['account_ref']
    assert lines[-1]['data']['stats']['radiant_catches'] == 1
