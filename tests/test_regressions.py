"""
Regression tests for confirmed bugs. None of them need model weights or a camera.
"""
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import face_api.run as run_module
import app.core.storage as storage_module
import app.api.routes as routes_module
from edge.boundary.crossing_engine import TrackObservation
from edge.boundary.manager import BoundaryManager
from edge.events.clip_manager import EventClipManager
from edge.events.event_hub import EventHub
from edge.face.identity_manager import IdentityManager

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _jpeg():
    return cv2.imencode(".jpg", np.full((112, 112, 3), 90, np.uint8))[1].tobytes()


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(storage_module, "SQLITE_PATH", str(tmp_path / "meta.db"))
    monkeypatch.setattr(storage_module, "IMAGES_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(storage_module, "RECORDINGS_DIR", str(tmp_path / "recordings"))
    instance = storage_module.Storage()
    monkeypatch.setattr(storage_module, "_storage", instance)
    return instance


@pytest.fixture
def client():
    return TestClient(run_module.create_app())


# ── Storage ──────────────────────────────────────────────────────────────────

def test_recording_cleanup_removes_the_file(storage):
    path = os.path.join(storage.recordings_dir, "old.mp4")
    open(path, "wb").write(b"x")
    rec = storage.start_recording("cam", "Cam", "old.mp4")
    with storage._get_connection() as conn:
        conn.execute("UPDATE recordings SET start_time=? WHERE id=?",
                     ((datetime.now() - timedelta(days=90)).isoformat(), rec))
    assert storage.cleanup_recordings(30) == 1
    assert not os.path.exists(path)


def test_idempotency_is_scoped_to_the_api_key(storage):
    storage.store_idempotency("req-1", "key-A", {"person_id": "a"})
    assert storage.check_idempotency("req-1", "key-A") == {"person_id": "a"}
    assert storage.check_idempotency("req-1", "key-B") is None
    storage.store_idempotency("req-1", "key-B", {"person_id": "b"})
    assert storage.check_idempotency("req-1", "key-B") == {"person_id": "b"}


def test_delete_person_removes_images_saved_without_a_person_row(storage):
    storage.save_image("person_x", _jpeg(), 1.0)
    assert storage.delete_person("person_x")
    assert storage.get_recent_images_global() == []


def test_evidence_cleanup_keeps_reference_photos(tmp_path):
    im = IdentityManager(str(tmp_path / "identities.sqlite"))
    old = (datetime.now() - timedelta(days=90)).isoformat()
    with im._get_conn() as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        for source in ("ENROLLMENT", "ENROLLMENT_BULK", "ENROLLMENT_ADD", "live"):
            conn.execute(
                "INSERT INTO face_images (image_id, person_id, path, camera_id, frame_id, timestamp,"
                " sharpness, recognition_similarity, quality_score, hash_sha256, source)"
                " VALUES (?, 'p', 'none', 'c', 0, ?, 1, 1, 1, ?, ?)",
                (source, old, source, source))
        conn.commit()
    assert im.cleanup_old_evidence(30) == 1
    assert len(im.get_reference_images("p")) == 3


# ── API ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("source", [
    "rtsp://admin:secret@10.0.0.2/s", "rtsp://admin:p@ss@10.0.0.2/s",
    "http://admin:secret@10.0.0.2/video", "rtmps://admin:secret@host/live",
])
def test_camera_credentials_are_masked(source):
    masked = routes_module._mask_source(source)
    assert "admin" not in masked and "secret" not in masked and "ss@" not in masked
    assert "***:***@" in masked


def test_saving_a_masked_url_keeps_the_real_password(client, tmp_path, monkeypatch):
    monkeypatch.setattr(routes_module, "_CAMERAS_JSON", str(tmp_path / "cameras.json"))
    real = "rtsp://admin:secret@10.0.0.2/s"
    client.post("/api/cameras", json={"id": "c1", "source": real})
    masked = client.get("/api/cameras").json()["cameras"][0]["source"]
    assert client.put("/api/cameras/c1", json={"source": masked, "label": "x"}).status_code == 200
    assert routes_module._read_cameras()[0]["source"] == real


@pytest.mark.parametrize("body", [{"retention_days": -1}, {"retention_days": "30"}])
def test_cleanup_rejects_bad_retention(client, body):
    assert client.post("/api/system/cleanup", json=body).status_code == 400


def test_login_can_be_enforced(monkeypatch):
    monkeypatch.setattr(run_module, "AUTH_ENABLED", True)
    c = TestClient(run_module.create_app())
    assert c.get("/api/cameras").status_code == 401
    assert c.get("/api/cameras", headers={"x-internal-token": run_module.SESSION_SECRET}).status_code == 200
    assert c.get("/api/health").status_code == 200


@pytest.mark.parametrize("endpoint", ["/api/vehicle/test-video", "/api/vehicle/test-video-stream"])
def test_vehicle_upload_name_cannot_escape_and_camera_id_is_honoured(client, monkeypatch, endpoint):
    import app.api.vehicle_routes as vr
    from edge.vehicle.schemas import VehicleTestResponse
    seen = {}

    class Fake:
        def process_uploaded_video(self, path, camera_id, fps_override=None):
            seen.update(path=path, camera=camera_id)
            return VehicleTestResponse(success=True, vehicles_detected=0, vehicles=[], total_frames=0,
                                       duration_seconds=0, clips_generated=0)

        def process_uploaded_video_stream(self, path, camera_id, fps_override=None):
            seen.update(path=path, camera=camera_id)
            yield "{}\n"

    monkeypatch.setattr(vr, "get_vehicle_manager", lambda: Fake())
    res = client.post(endpoint, files={"file": ("../escaped.mp4", b"data", "video/mp4")},
                      data={"camera_id": "GATE_7"})
    assert res.status_code == 200
    assert os.path.dirname(os.path.realpath(seen["path"])) == os.path.realpath(vr.UPLOAD_DIR)
    assert seen["camera"] == "GATE_7"


def test_boundary_upload_name_cannot_escape(client, monkeypatch):
    import app.api.boundary_routes as br
    seen = {}

    class Fake:
        def process_uploaded_video_stream(self, video_path, **kwargs):
            seen["path"] = video_path
            yield "{}\n"

    monkeypatch.setattr(br, "get_boundary_manager", lambda: Fake())
    res = client.post("/api/boundary/test-video",
                      files={"file": ("../escaped.mp4", b"data", "video/mp4")})
    assert res.status_code == 200
    assert os.path.basename(os.path.dirname(seen["path"])).startswith("boundary_test_")


def test_state_upload_status_can_be_queried(client, storage, monkeypatch):
    from app.services.face_service import FaceService
    ids = iter(["person_1", "person_2"])
    monkeypatch.setattr(FaceService, "enroll_person_bulk",
                        lambda self, **kw: {"success": True, "person_id": next(ids)})
    key, _ = storage.create_api_key("State", "KA")
    headers = {"X-API-Key": key}
    for person_id in ("person_1", "person_2"):  # same name twice must work
        res = client.post("/api/v1/wanted", headers=headers, data={"name": "A B", "crime": "c"},
                          files={"image": ("a.jpg", b"x" * 2048, "image/jpeg")})
        assert res.status_code == 201
        status = client.get(f"/api/v1/wanted/{person_id}", headers=headers)
        assert status.status_code == 200 and status.json()["crime"] == "c"
    assert len(storage.get_recent_api_uploads()) == 2


def test_remote_camera_unregister_drops_last_frame():
    import app.api.remote_camera_routes as rc
    rc._REMOTE_FRAME_IDS["gone"] = (b"jpg", time.time(), 1)
    rc.unregister_remote_stream("gone")
    assert "gone" not in rc._REMOTE_FRAME_IDS


# ── Boundary / events ────────────────────────────────────────────────────────

def test_tracker_reset_discards_tracker_list():
    from edge.boundary.adapter import BoundaryTrackingAdapter

    class Holder:
        pass

    adapter = BoundaryTrackingAdapter.__new__(BoundaryTrackingAdapter)
    adapter._cached_observations, adapter._calibration_intervals = [], []
    adapter.model = Holder()
    adapter.model.predictor = Holder()
    adapter.model.predictor.trackers = [object()]
    adapter.reset()
    assert not hasattr(adapter.model.predictor, "trackers")


def _manager(tmp_path, hub=None):
    return BoundaryManager(config_path=str(tmp_path / "config.json"), event_hub=hub,
                           clip_manager=hub.clip_manager if hub else None)


def test_partial_threshold_update_keeps_other_values(tmp_path):
    bm = _manager(tmp_path)
    bm.set_anomaly_thresholds("c", {"loitering_time": 40.0})
    saved = bm.set_anomaly_thresholds("c", {"group_min_size": 5})
    assert saved["loitering_time"] == 40.0 and saved["group_min_size"] == 5


def test_touch_tolerance_survives_restart(tmp_path):
    _manager(tmp_path).set_boundary_line("c", 0, .5, 1, .5, touch_tolerance=0.07)
    assert _manager(tmp_path).get_config("c")["touch_tolerance"] == 0.07


def test_second_upload_on_same_camera_still_detects_crossing(tmp_path):
    bm = _manager(tmp_path)
    frame = np.zeros((100, 100, 3), np.uint8)
    seq = [(t, frame, [TrackObservation(1, (40, y - 20, 60, y), "person", 1.0, t)])
           for t, y in ((0.0, 30), (0.5, 80))]
    line = {"x1": 0, "y1": 0.5, "x2": 1, "y2": 0.5}
    for _ in range(2):
        result = bm.process_uploaded_video("x", camera_id="c", line=line,
                                           precomputed_frames_and_tracks=seq)
        assert result["line_crossings"]["total"] == 1


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_clip_with_odd_dimensions_encodes(tmp_path):
    cm = EventClipManager(output_dir=str(tmp_path))
    frames = [np.zeros((479, 641, 3), np.uint8)] * 10
    assert cm._write_mp4(frames, str(tmp_path / "odd.mp4"), fps=10)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_clips_are_cut_from_the_file_and_pending_ones_flushed(tmp_path):
    video = str(tmp_path / "in.mp4")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for i in range(200):
        writer.write(np.full((64, 64, 3), i % 255, np.uint8))
    writer.release()

    cm = EventClipManager(output_dir=str(tmp_path / "clips"))
    results = cm.extract_clips_from_video(video, [("late", 19.0), ("early", 1.0), ("mid", 10.0)], 10)
    assert set(results) == {"early", "mid", "late"} and all(ok for ok, _ in results.values())
    length = cv2.VideoCapture(results["mid"][1]).get(cv2.CAP_PROP_FRAME_COUNT)
    assert 99 <= length <= 102  # 5 s either side at 10 fps

    done = []
    cm.add_frame("cam", np.zeros((64, 64, 3), np.uint8), 100.0)
    cm.trigger_clip("cam", "e1", 100.0, on_complete=lambda *a: done.append(a))
    cm.flush("cam")
    cm._executor.shutdown(wait=True)
    assert done and done[0][2] is True


def test_watchlist_match_and_boundary_crossing_raise_alert(tmp_path, monkeypatch):
    import edge.events.event_hub as hub_module
    from edge.events.correlation import CorrelationEngine

    hub = EventHub(db_path=str(tmp_path / "e.db"),
                   clip_manager=EventClipManager(output_dir=str(tmp_path / "clips")))
    monkeypatch.setattr(hub_module, "_global_event_hub", hub)
    monkeypatch.setattr("edge.events.correlation.get_event_hub", lambda: hub)
    CorrelationEngine()  # subscribes to the fresh hub
    hub.log_event("ANPR_MATCH", "VEHICLE", "cam", timestamp=100.0, generate_clip=False)
    hub.log_event("CROSSING", "BOUNDARY", "cam", timestamp=101.0, generate_clip=False)
    deadline = time.time() + 2
    while time.time() < deadline and not hub.list_events(subsystem="CORRELATION"):
        time.sleep(0.05)
    assert [e.event_type for e in hub.list_events(subsystem="CORRELATION")] == ["ALERT"]


def test_watchlist_plate_formatting_is_ignored(tmp_path):
    from edge.vehicle.manager import VehicleManager
    from edge.vehicle.schemas import VehicleObservation, VehicleWatchlistEntry

    vm = VehicleManager()
    vm.event_hub = EventHub(db_path=str(tmp_path / "e.db"),
                            clip_manager=EventClipManager(output_dir=str(tmp_path / "clips")))
    for bucket in (vm._emitted_detection, vm._emitted_identification, vm._emitted_match):
        bucket["c"] = set()
    vm.add_to_watchlist(VehicleWatchlistEntry(plate_text="ka 01-ab 1234", reason="r"))
    obs = VehicleObservation(camera_id="c", track_id=1, timestamp=1.0, bbox=[0, 0, 1, 1],
                             vehicle_class="car", plate_text="KA01AB1234", plate_status="CONFIRMED")
    vm._handle_events("c", None, 1.0, obs)
    assert vm.event_hub.list_events(event_type="ANPR_MATCH")
    vm.remove_from_watchlist("KA01AB1234")
    assert vm.get_watchlist() == []


def test_updating_a_person_with_null_fields_is_not_an_error(client, tmp_path, monkeypatch):
    import app.services.face_service as fs
    im = IdentityManager(str(tmp_path / "identities.sqlite"))
    monkeypatch.setattr(fs, "_get_edge_components", lambda: (im, None, None, None, None, None))
    person = im.enroll_person("person_n", "Name", "STAFF")
    res = client.put(f"/api/persons/{person.person_id}", json={"display_name": None})
    assert res.status_code == 200


def test_border_touch_does_not_swallow_the_crossing():
    from edge.boundary.crossing_engine import CrossingEngine
    from edge.boundary.geometry import NormalizedLine

    engine = CrossingEngine()
    line = NormalizedLine(x1=0, y1=0.5, x2=1, y2=0.5).to_pixel_line(100, 100)
    directions = []
    for i, foot in enumerate((30, 40, 48, 58, 70)):  # walks up to the line, then over it
        obs = [TrackObservation(1, (40, foot - 20, 60, foot), "person", 1.0, i * 0.1)]
        events = engine.check_line_crossings("main", line, 1, obs, timestamp=i * 0.1,
                                             touch_tolerance_px=3)
        directions += [e.direction for e in events]
    assert directions[0] == "BORDER_TOUCH" and len(directions) == 2
    assert directions[1] in ("INTRUDING", "RETREATING")


# ── Face service: enrolled identities, search, reset, live recognition ────────

@pytest.fixture
def face_data(tmp_path, monkeypatch, storage):
    """Isolated IdentityManager + vector store; no face model needed."""
    import app.core.vector_db as vdb
    import app.services.face_service as fs
    monkeypatch.setenv("SIH26187_DATA", str(tmp_path))
    monkeypatch.setattr(fs, "_identity_manager", None)
    monkeypatch.setattr(vdb, "FAISS_INDEX_PATH", str(tmp_path / "legacy.faiss"))
    monkeypatch.setattr(vdb, "_vector_db", None)

    vector = np.zeros(512, np.float32)
    vector[0] = 1.0

    class Encoder:
        def detect_and_encode(self, image):
            return vector, {"det_score": 0.9, "bbox": [0, 0, 100, 100]}

    monkeypatch.setattr(fs, "get_encoder", lambda: Encoder())
    im, wl, *_ = fs._get_edge_components()
    im.enroll_person("person_e", "Asha", "STAFF")
    im.add_embedding("person_e", vector.tobytes(), "v1", 1.0, "ENROLLMENT")
    wl.rebuild_index()
    return fs


def test_enrolled_person_is_found_by_search(client, face_data):
    assert client.get("/api/search", params={"name": "Asha"}).json()["person_id"] == "person_e"
    assert client.get("/api/person/person_e").json()["person"]["name"] == "Asha"
    import base64
    found = client.post("/api/search", json={"img": base64.b64encode(_jpeg()).decode()}).json()
    assert found["match"] is True and found["person_id"] == "person_e"


def test_reset_also_clears_enrolled_identities(client, face_data):
    assert client.delete("/api/reset").status_code == 200
    assert client.get("/api/persons").json()["persons"] == []
    im, wl, *_ = face_data._get_edge_components()
    assert wl.index.ntotal == 0


def test_repeat_match_alert_does_not_crash(client, face_data, monkeypatch):
    result = {"success": True, "match_status": "MATCH", "temporal_state": "CONFIRMED",
              "matched_identity_id": "person_e", "matched_identity_name": "Asha", "action": "none"}
    monkeypatch.setattr(routes_module.face_service, "recognize_live_frame", lambda *a, **k: result)
    routes_module._person_alert_throttles.clear()
    res = client.post("/api/recognize_live", data={"camera_id": "c", "track_id": "1"},
                      files={"image": ("f.jpg", _jpeg(), "image/jpeg")})
    assert res.status_code == 200
    assert client.get("/api/events/live").json()["events"][0]["matched_identity_id"] == "person_e"


def test_live_embeddings_are_capped_per_person(tmp_path):
    im = IdentityManager(str(tmp_path / "identities.sqlite"))
    im.enroll_person("p", "P", "STAFF")
    im.add_embedding("p", b"0", "v1", 1.0, "ENROLLMENT")
    for i in range(5):
        im.add_embedding("p", str(i).encode(), "v1", 1.0, "live_recognition")
    assert im.prune_embeddings("p", "live_recognition", 3) == 2
    kept = sorted(e.embedding_vector for e in im.get_all_embeddings() if e.source == "live_recognition")
    assert kept == [b"2", b"3", b"4"]
    assert any(e.source == "ENROLLMENT" for e in im.get_all_embeddings())


def test_only_live_evidence_expires_from_the_image_store(storage):
    kept = storage.save_image("p", _jpeg(), 1.0)
    live = storage.save_image("p", _jpeg(), 1.0)
    storage.set_image_source(live, "live_evidence")
    with storage._get_connection() as conn:
        conn.execute("UPDATE images SET created_at=?", ((datetime.now() - timedelta(days=90)).isoformat(),))
    assert storage.cleanup_live_evidence(30) == 1
    assert storage.get_image_bytes(kept) and storage.get_image_bytes(live) is None


def test_expired_throttle_entries_are_dropped():
    throttle = {i: 0.0 for i in range(1500)}
    throttle["fresh"] = 100.0
    routes_module._prune_throttle(throttle, 110.0, 30)
    assert throttle == {"fresh": 100.0}


# ── Buffers, event dates, routes ─────────────────────────────────────────────

def test_clip_buffer_stores_compressed_frames(tmp_path):
    mgr = EventClipManager(output_dir=str(tmp_path))
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    mgr.add_frame("c", frame, 1.0)
    buf = mgr._get_buffer("c")
    assert buf._buffer[0][1].nbytes < frame.nbytes / 10
    assert buf.get_slice(0, 2)[0][1].shape == frame.shape


def test_uploaded_video_events_are_dated_now_not_1970(tmp_path):
    hub = EventHub(db_path=str(tmp_path / "e.db"),
                   clip_manager=EventClipManager(output_dir=str(tmp_path / "clips")))
    bm = BoundaryManager(config_path=str(tmp_path / "cfg.json"), event_hub=hub,
                         clip_manager=hub.clip_manager)
    bm.set_boundary_line("c", 0, 0.5, 1, 0.5)
    bm._reset_camera_state("c")
    for i, foot in enumerate((100, 140, 180, 300, 340)):
        obs = [TrackObservation(1, (300, foot - 80, 340, foot), "person", 1.0, i * 0.1)]
        bm.process_frame("c", None, obs, timestamp=i * 0.1, frame_shape=(480, 640), live=False)
    events = hub.list_events(camera_id="c")
    assert events and all(abs(e.timestamp - time.time()) < 60 for e in events)
    assert all(t < 1 for _, t in bm._deferred_clips["c"])  # clips still use the video offset
    assert hub.cleanup_old_events(30)[0] == 0


def test_camera_page_redirects_instead_of_erroring(client):
    res = client.get("/camera", follow_redirects=False)
    assert res.status_code == 303 and res.headers["location"] == "/preview"


def test_debug_endpoint_needs_login_when_auth_is_on(monkeypatch):
    monkeypatch.setattr(run_module, "AUTH_ENABLED", True)
    client = TestClient(run_module.create_app())
    assert client.get("/api/debug/last_upload").status_code == 401
    assert client.get("/api/health").status_code == 200
