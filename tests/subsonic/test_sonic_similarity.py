"""OpenSubsonic's sonicSimilarity extension (getSonicSimilarTracks and
findSonicPath): the shape it answers in, the order, what it leaves out, and
that a profile's rules hold for songs found by sound too."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

web_server = pytest.importorskip("web_server")

from api import subsonic as API  # noqa: E402
from core.analysis import sonic  # noqa: E402
from core.subsonic import library as L  # noqa: E402
from tests.subsonic.test_api import NS, body, call, db, env, key  # noqa: E402, F401


@pytest.fixture(autouse=True)
def heard(monkeypatch):
    """every song asked for on the spot, and nothing really analysed"""
    from core.analysis import worker
    # a file before this one may have left /rest on a library of its own
    monkeypatch.setattr(API, "get_database", web_server.get_database)
    monkeypatch.setattr(API, "config_manager", web_server.config_manager)
    asked = []
    monkeypatch.setattr(worker, "analyze_now", lambda _db, tid, **k: asked.append(tid) or False)
    sonic.reset()
    yield asked
    sonic.reset()


def index(db, songs):
    """a sonic index made by hand: {track id: (angle, artist)}, a small angle
    apart sounds alike"""
    ids = list(songs)
    angle = np.array([songs[t][0] for t in ids], np.float32)
    sonic._index = sonic.Index(
        np.array(ids, np.int64), np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32),
        np.full(len(ids), np.nan, np.float32), [None] * len(ids),
        np.array([songs[t][1] for t in ids], np.int64), ["song %d" % t for t in ids])
    sonic._index_db, sonic._stale_since = sonic._library_of(db), None


def ids(out):
    return [m["entry"]["id"] for m in out["sonicMatch"]]


def tr(*tids):
    return [L.sid(L.TRACK, t) for t in tids]


def test_the_extension_is_listed(env):
    ext = body(call("getOpenSubsonicExtensions", {}))["openSubsonicExtensions"]
    assert {"name": "sonicSimilarity", "versions": [1]} in ext


def test_similar_tracks_come_closest_first_with_their_score(env, db):
    app = env.app(env.profile()[0])
    seed, near, mid, far = (env.track(t)[0] for t in ("Seed", "Near", "Mid", "Far"))
    index(db, {seed: (0, 1), far: (2.5, 2), mid: (0.8, 3), near: (0.2, 4)})
    out = body(call("getSonicSimilarTracks", key(app), id=L.sid(L.TRACK, seed)))
    assert out["status"] == "ok"
    assert ids(out) == tr(near, mid, far), "the song itself isn't in its own list"
    scores = [m["similarity"] for m in out["sonicMatch"]]
    assert scores[0] == pytest.approx(np.cos(0.2), abs=1e-3)
    assert scores[-1] == 0.0, "never below zero"
    assert out["sonicMatch"][0]["entry"]["title"] == "Near"
    assert ids(body(call("getSonicSimilarTracks", key(app), id=L.sid(L.TRACK, seed), count=1))) == tr(near)


def test_the_xml_is_one_element_a_match(env, db):
    app = env.app(env.profile()[0])
    seed, near = env.track("Seed")[0], env.track("Near")[0]
    index(db, {seed: (0, 1), near: (0.2, 2)})
    r = call("getSonicSimilarTracks", key(app), fmt="xml", id=L.sid(L.TRACK, seed))
    matches = ET.fromstring(r.get_data(as_text=True)).findall(NS + "sonicMatch")
    assert len(matches) == 1 and 0.9 < float(matches[0].get("similarity")) < 1
    assert matches[0].find(NS + "entry").get("id") == L.sid(L.TRACK, near)


def test_a_path_starts_and_ends_where_asked(env, db):
    app = env.app(env.profile()[0])
    songs = [env.track("Step %d" % i)[0] for i in range(7)]
    index(db, {t: (i * 0.25, i + 1) for i, t in enumerate(songs)})
    out = body(call("findSonicPath", key(app), startSongId=L.sid(L.TRACK, songs[0]),
                    endSongId=L.sid(L.TRACK, songs[-1]), count=4))
    path = ids(out)
    assert len(path) == 4 and [path[0], path[-1]] == tr(songs[0], songs[-1])
    scores = [m["similarity"] for m in out["sonicMatch"]]
    assert scores[0] == 1.0 and scores == sorted(scores, reverse=True), "each one is to the start song"
    same = body(call("findSonicPath", key(app), startSongId=L.sid(L.TRACK, songs[0]),
                     endSongId=L.sid(L.TRACK, songs[0])))
    assert ids(same) == tr(songs[0])


def test_a_song_not_analysed_is_listened_to_and_answers_empty(env, db, heard):
    app = env.app(env.profile()[0])
    known, new = env.track("Known")[0], env.track("New")[0]
    index(db, {known: (0, 1)})
    out = body(call("getSonicSimilarTracks", key(app), id=L.sid(L.TRACK, new)))
    assert out["status"] == "ok" and out["sonicMatch"] == []
    assert heard == [new]
    out = body(call("findSonicPath", key(app), startSongId=L.sid(L.TRACK, known), endSongId=L.sid(L.TRACK, new)))
    assert out["status"] == "ok" and out["sonicMatch"] == []


def test_explicit_songs_stay_hidden_from_a_kids_profile(env, db):
    kid = env.profile("kids", {"music.apps": True})[0]
    app = env.app(kid)
    seed, bad, end = env.track("Seed")[0], env.track("Bad", explicit=1)[0], env.track("End")[0]
    index(db, {seed: (0, 1), bad: (0.2, 2), end: (0.4, 3)})
    k = key(app)
    assert ids(body(call("getSonicSimilarTracks", k, id=L.sid(L.TRACK, seed)))) == tr(end)
    assert ids(body(call("findSonicPath", k, startSongId=L.sid(L.TRACK, seed),
                         endSongId=L.sid(L.TRACK, end)))) == tr(seed, end)
    # and it can't be started from either
    assert body(call("getSonicSimilarTracks", k, id=L.sid(L.TRACK, bad)))["error"]["code"] == 70


def test_a_blocked_artist_is_left_out(env, db, monkeypatch):
    from core.discovery.blocked import BlockedArtists
    app = env.app(env.profile()[0])
    seed, no, yes = (env.track(t)[0] for t in ("Seed", "No", "Yes"))
    index(db, {seed: (0, 1), no: (0.1, 2), yes: (0.3, 3)})
    monkeypatch.setattr(BlockedArtists, "library_artist_ids", lambda self: frozenset({2}))
    assert ids(body(call("getSonicSimilarTracks", key(app), id=L.sid(L.TRACK, seed)))) == tr(yes)


def test_a_song_you_dont_own_answers_empty_or_as_the_copy_you_have(env, db, monkeypatch):
    from core.subsonic import on_the_fly as OTF
    app = env.app(env.profile()[0])
    own, near = env.track("Mine")[0], env.track("Near")[0]
    index(db, {own: (0, 1), near: (0.2, 2)})
    rows = {1: {"title": "Mine", "artist": "Artist %s" % env.tag, "duration_ms": 200000},
            2: {"title": "Nobody Has This", "artist": "Someone", "duration_ms": 200000}}
    monkeypatch.setattr(OTF, "get_track", lambda _db, n: rows.get(n))
    k = key(app)
    assert ids(body(call("getSonicSimilarTracks", k, id=L.sid(L.OTF, 1)))) == tr(near)
    assert body(call("getSonicSimilarTracks", k, id=L.sid(L.OTF, 2)))["sonicMatch"] == []
    assert body(call("getSonicSimilarTracks", k, id=L.sid(L.OTF, 3)))["error"]["code"] == 70


def test_what_is_refused(env):
    app = env.app(env.profile()[0])
    song = L.sid(L.TRACK, env.track("Song")[0])
    k = key(app)
    assert body(call("getSonicSimilarTracks", k))["error"]["code"] == 10
    assert body(call("findSonicPath", k, startSongId=song))["error"]["code"] == 10
    assert body(call("getSonicSimilarTracks", k, id=L.sid(L.TRACK, 999_999_9)))["error"]["code"] == 70
    assert body(call("getSonicSimilarTracks", {}, id=song))["status"] == "failed"
