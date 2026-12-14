#!/usr/bin/env python3
"""Live service of the CS 549 Lecture 9 PushT lab (Lab B): local physics and local ONNX inference.

    uv run --project demos/pusht --locked python demos/pusht/serve.py            # serve on 127.0.0.1:8549
    uv run --project demos/pusht --locked python demos/pusht/serve.py --check    # rehearsal check, exit 0/1
    options: --port N   --models DIR (default demos/pusht/models)   --presets FILE   --page FILE   --quiet

Standard library only (plus the lab's own engine and policy modules). Binds 127.0.0.1 only. GET / serves the
built page pusht_lab_9.html; POST /api takes a text/plain body holding one JSON message (protocol 1, the design notes
section 9.3) and answers with one JSON reply. The page owns the clock: it asks for 1-10 physics substeps at a
time ("lockstep"), and the service plans with the policy whenever a control boundary finds the action queue empty.
A step reply that ends on a control boundary already contains the plan due at that boundary (made from the same
observations, so the episode is unchanged), so the page can show a due plan before it shows or advances that state.
Inference takes zero simulated time; its wall time is measured and reported in every plan event.

Messages (every reply echoes "id" and gives "server_ms"):
  hello  {cmd:"hello", protocol:1} -> {type:"hello", protocol, server, models, presets, tables, limits, training}
  reset  {cmd:"reset", session, run:{stage, start:{preset}|{seed}|{heldout}|{state:[5]}, arms:[{policy, K, Ta}],
          noiseSeed?, disturbance: null | {preset:"P1"|"P2"|"P3", at?} | {kind:"place", at, dx, dy, dth}}}
         -> {type:"run", runId, arms:[{state, cond, events}], config}
  plan   {cmd:"plan", session} -> {type:"frames", sub0, arms:[{states:[], events:[plan...]}]}
  step   {cmd:"step", session, n:1..10, mouse:{down, x, y}|null} -> {type:"frames", sub0, arms:[{states, events}]}
  debug  {cmd:"debug", session} -> {type:"debug", arms:[{cond, in_sha256, out_sha256, evals}]}
  errors -> {type:"error", id, msg}
Events: plan, action, obs, disturb, disturb_rejected, grab, release, done (fields in DESIGN 9.3).

The Service class below is transport-free; pusht_record_9.py drives it in-process with the same messages.
"""
import argparse
import collections
import hashlib
import http.server
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

PROTOCOL = 1
DEFAULT_PORT = 8549
MAX_SESSIONS, IDLE_S = 8, 15 * 60
STAGES = ("generate", "replan", "disturb", "compare")

# ================================================================ adapter: the only code that touches the
# engine and policy modules (pusht_engine_9 / pusht_policy_9, owned by the training chain; DESIGN 9.1, 3.4).
import pusht_engine_9 as _ENG  # noqa: E402
import pusht_policy_9 as _POL  # noqa: E402

BACKEND = "pusht_engine_9 + pusht_policy_9"
T_MAX = int(_POL.T_MAX)
SUCCESS = float(_ENG.SUCCESS_THRESHOLD)
SUBSTEPS = int(_ENG.SUBSTEPS)                         # 100 Hz physics, 10 Hz control
T_DISTURB = int(_ENG.DISTURB_AT_DEFAULT)              # DESIGN 6: after the 2nd action of the chunk planned at t = 24
# Executed actions per plan offered by the page (DESIGN 18, classroom entry item 4). The executed slice below is the
# generic A[1 : 1 + Ta], identical to pusht_eval_9.py for every Ta; pusht_policy_9.TA_CHOICES (training chain) stays (2, 8).
TA_CLASSROOM = (1, 2, 4, 8)
LIMITS = {"K": {k: list(v) for k, v in _POL.K_CLASSROOM.items()}, "Ta": list(TA_CLASSROOM), "tMax": T_MAX}
DISTURB_PRESETS = {k: v["label"] for k, v in _ENG.PRESETS.items()}


def new_engine():
    return _ENG.PushTEngine()


def engine_start(eng, start):
    return np.asarray(eng.start({k: start[k] for k in ("seed", "heldout", "state") if k in start}), np.float64)


def engine_substep(eng, target):
    """One 0.01 s substep towards target; returns the state after it."""
    return np.asarray(eng.step_substeps(1, target), np.float64).reshape(-1, 5)[-1]


def engine_disturb(eng, spec):
    """-> {applied, reason, before, after, dx, dy, dth} (DESIGN 6 place event)."""
    if spec.get("kind") == "place":
        d = (float(spec.get("dx", 0)), float(spec.get("dy", 0)), float(spec.get("dth", 0)))
        before = eng.read_state().tolist()
        applied, reason = eng.place(*d)
        out = {"applied": bool(applied), "reason": reason, "before": before, "after": eng.read_state().tolist()}
    else:
        out = dict(eng.place_preset(spec["preset"]))
        d = out["delta"]
    out.update(dx=float(d[0]), dy=float(d[1]), dth=float(d[2]))
    return out


def open_net(path):
    return _POL.OrtNet(path, threads=1)


def cond_of(history):
    return np.asarray(_POL.build_cond(history), np.float32)


def plan_chunk(policy, net, K, history, noise_seed, r):
    """dict: cond, noise (normalised), traj ((K+1)x16x2) and pred (Kx16x2) in table units, net_t, deck, evals."""
    return _POL.Policy(policy, net, K).plan(history, noise_seed, r)


def default_noise_seed(start):
    return int(_POL.default_noise_seed(start))
# ================================================================ end of adapter


def r2(a, d=2):
    """Nested lists of floats rounded to d decimals (display payloads)."""
    return np.round(np.asarray(a, np.float64), d).tolist()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TimedNet:
    """Wraps the policy network: counts evaluations, times them, keeps the last inputs and outputs (debug)."""

    def __init__(self, net):
        self.net, self.evals, self.ms = net, 0, 0.0
        self.last_in, self.last_out = None, None

    def __call__(self, sample, t, cond):
        t0 = time.perf_counter()
        out = self.net(sample, t, cond)
        self.ms += 1e3 * (time.perf_counter() - t0)
        self.evals += 1
        self.last_in = (np.asarray(sample, np.float32).tobytes() + np.asarray(t, np.float32).tobytes()
                        + np.asarray(cond, np.float32).tobytes())
        self.last_out = np.asarray(out, np.float32).tobytes()
        return out


class Arm:
    def __init__(self, idx, policy, K, Ta, net, start, noise_seed, disturbance):
        self.idx, self.policy, self.K, self.Ta = idx, policy, K, Ta
        self.net = TimedNet(net)
        self.eng = new_engine()
        s0 = engine_start(self.eng, start)
        self.states = [s0]                 # states[i] = state after i substeps
        self.obs_states = {0: s0}          # observation frames, by control step
        self.queue = []                    # [(j, target)] still to execute
        self.plan_t = None                 # control step of the current plan
        self.r = 0                         # plans so far
        self.observed_t, self.acted_t = -1, -1
        self.target = None
        self.best = 0.0
        self.done = None
        self.noise_seed = noise_seed
        self.disturbance = disturbance
        self.grabbed = False
        self.last_cond = None
        self.evals_total, self.plan_ms = 0, []

    @property
    def sub(self):
        return len(self.states) - 1

    def observe(self, t, events):
        """Observation t (after action t-1's substeps): disturbance first if due, then coverage and the end tests."""
        if t <= self.observed_t:
            return
        self.observed_t = t
        d = self.disturbance
        # as pusht_eval_9.Arm.step: the event is skipped when the episode has just succeeded (coverage > 0.95 at t_d)
        if d is not None and t == int(d.get("at", T_DISTURB)) and t > 0 and not float(self.eng.coverage()) > SUCCESS:
            res = engine_disturb(self.eng, d)
            name = d.get("preset", "place")
            if res["applied"]:
                s = np.asarray(self.eng.read_state(), np.float64)
                self.states[-1] = s
                events.append({"type": "disturb", "sub": self.sub, "t": t, "preset": name, "before": res["before"],
                               "after": s.tolist(), "dx": res["dx"], "dy": res["dy"], "dth": res["dth"]})
            else:
                events.append({"type": "disturb_rejected", "sub": self.sub, "t": t, "preset": name,
                               "reason": res["reason"]})
        s = self.states[-1]
        self.obs_states[t] = s
        cov = float(self.eng.coverage())
        succ = cov > SUCCESS and t > 0
        if t > 0:                                    # max coverage over control steps, start pose excluded (as eval)
            self.best = max(self.best, cov)
        events.append({"type": "obs", "sub": self.sub, "t": t, "coverage": cov, "best": self.best, "success": succ})
        if succ:
            self.done = {"type": "done", "sub": self.sub, "t": t, "reason": "success"}
        elif t >= T_MAX:
            self.done = {"type": "done", "sub": self.sub, "t": t, "reason": "timeout"}
        if self.done:
            events.append(self.done)

    def plan(self, t, events):
        if self.queue or self.done:
            return
        hist = [self.obs_states.get(t - 1, self.obs_states[t]), self.obs_states[t]]
        e0, m0 = self.net.evals, self.net.ms
        t0 = time.perf_counter()
        res = plan_chunk(self.policy, self.net, self.K, hist, self.noise_seed, self.r)
        ms = 1e3 * (time.perf_counter() - t0)
        traj, pred = np.asarray(res["traj"], np.float64), np.asarray(res["pred"], np.float64)
        evals = self.net.evals - e0
        self.last_cond = np.asarray(res["cond"], np.float32)
        self.evals_total += evals
        self.plan_ms.append(ms)
        self.queue = [(j, traj[-1][j].tolist()) for j in range(1, 1 + self.Ta)]
        self.plan_t = t
        events.append({"type": "plan", "sub": self.sub, "t": t, "r": self.r, "policy": self.policy,
                       "sampler": "ddim" if self.policy == "diffusion" else "euler",
                       "net_t": [float(v) for v in res["net_t"]], "deck": [float(v) for v in res["deck"]],
                       "traj": r2(traj), "pred": r2(pred), "noise": np.round(np.asarray(res["noise"]), 6).tolist(),
                       "cond": np.round(self.last_cond.astype(np.float64), 6).tolist(),
                       "exec": [1, 1 + self.Ta], "evals": evals, "ms": round(ms, 3),
                       "net_ms": round(self.net.ms - m0, 3)})
        self.r += 1

    def act(self, t, events):
        if t <= self.acted_t or self.done:
            return
        self.plan(t, events)
        j, target = self.queue.pop(0)
        self.acted_t = t
        self.target = target
        events.append({"type": "action", "sub": self.sub, "t": t, "j": j, "target": target})

    def mouse(self, m, events):
        if m and m.get("down"):
            x, y = float(m["x"]), float(m["y"])
            if not self.grabbed:
                if self.eng.grab(x, y):
                    self.grabbed = True
                    events.append({"type": "grab", "sub": self.sub, "x": x, "y": y})
            else:
                self.eng.drag(x, y)
        elif self.grabbed:
            self.eng.release()
            self.grabbed = False
            events.append({"type": "release", "sub": self.sub})

    def substep(self, events):
        """Advance one 0.01 s substep (control boundary work first). Returns the new state or None if done."""
        if self.done:
            return None
        s = self.sub
        if s % SUBSTEPS == 0:
            t = s // SUBSTEPS
            self.observe(t, events)
            if self.done:
                return None
            self.act(t, events)
        new = engine_substep(self.eng, self.target)
        self.states.append(new)
        if self.sub % SUBSTEPS == 0:                 # eagerly finish the observation (disturbance edits the state)
            self.observe(self.sub // SUBSTEPS, events)
        return self.states[-1]


class Run:
    def __init__(self, service, spec):
        self.id = secrets.token_hex(6)
        stage = spec.get("stage")
        if stage not in STAGES:
            raise ValueError("unknown stage %r" % stage)
        start = dict(spec.get("start") or {})
        noise_seed = spec.get("noiseSeed")
        dist = spec.get("disturbance")
        preset = None
        if "preset" in start:
            preset = service.preset(start["preset"])
            start = dict(preset["start"])
            if noise_seed is None:
                noise_seed = preset.get("noiseSeed")
        if not any(k in start for k in ("seed", "heldout", "state")):
            raise ValueError("start needs preset, seed, heldout or state")
        if "state" in start and len(start["state"]) != 5:
            raise ValueError("state needs 5 numbers")
        if noise_seed is None:
            noise_seed = default_noise_seed(start)
        if dist is not None:
            if dist.get("kind") != "place" and dist.get("preset") not in DISTURB_PRESETS:
                raise ValueError("disturbance must be null, {preset: P1|P2|P3} or {kind: place}")
            dist = dict(dist)
            dist.setdefault("at", T_DISTURB)
            if not (0 < int(dist["at"]) < T_MAX):
                raise ValueError("disturbance time out of range")
        arms = spec.get("arms") or []
        if not 1 <= len(arms) <= 2:
            raise ValueError("one or two arms")
        self.arms = []
        for i, a in enumerate(arms):
            pol, K, Ta = a.get("policy"), a.get("K", 10), a.get("Ta", 8)
            if pol not in ("diffusion", "flow"):
                raise ValueError("policy must be diffusion or flow")
            if K not in LIMITS["K"][pol]:
                raise ValueError("K=%r not offered for %s (%s)" % (K, pol, LIMITS["K"][pol]))
            if Ta not in LIMITS["Ta"]:
                raise ValueError("Ta must be one of %s" % (LIMITS["Ta"],))
            self.arms.append(Arm(i, pol, int(K), int(Ta), service.net(pol), start, int(noise_seed), dist))
        self.config = {"stage": stage, "start": start, "preset": preset["id"] if preset else None,
                       "noiseSeed": int(noise_seed), "disturbance": dist, "tMax": T_MAX,
                       "arms": [{"policy": a.policy, "K": a.K, "Ta": a.Ta,
                                 "sampler": "ddim" if a.policy == "diffusion" else "euler"} for a in self.arms]}
        self.reset_events = []
        for a in self.arms:
            ev = []
            a.observe(0, ev)
            self.reset_events.append(ev)

    def frames(self, n, mouse=None, plan_only=False):
        sub0 = max(a.sub for a in self.arms) + 1
        out = []
        for i, a in enumerate(self.arms):
            ev, states, first = [], [], a.sub + 1
            if plan_only:
                if not a.done and a.sub % SUBSTEPS == 0:
                    a.plan(a.sub // SUBSTEPS, ev)
            else:
                if i == 0:
                    a.mouse(mouse, ev)
                for _ in range(n):
                    s = a.substep(ev)
                    if s is None:
                        break
                    states.append(s.tolist())
                # Packet boundary (review B1): a reply that ends exactly on a control boundary also carries the plan
                # due there, so the page never shows that state with the previous plan. The plan only reads the
                # recorded observations (obs_states), so making it here instead of at the start of the next substep
                # changes nothing in the episode; act() then finds the queue full and does not plan again.
                if not a.done and a.sub % SUBSTEPS == 0:
                    a.plan(a.sub // SUBSTEPS, ev)
            out.append({"sub0": first, "states": states, "events": ev, "sub": a.sub, "done": a.done is not None})
        return {"type": "frames", "sub0": sub0, "arms": out}


class Service:
    def __init__(self, models_dir, presets_file=None, tables_file=None):
        self.models_dir = models_dir
        self.manifest, self.models, self.nets = self._load_models(models_dir)
        self.presets = self._load_presets(presets_file)
        self.tables = self._load_json(tables_file) if tables_file and os.path.exists(tables_file) else None
        self.training = self._training_facts()
        self.sessions = collections.OrderedDict()
        self.lock = threading.Lock()
        self.info = server_info()

    # ---------------------------------------------------------------- set-up
    @staticmethod
    def _load_json(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _load_models(self, d):
        man_path = os.path.join(d, "model_manifest_9.json")
        man = self._load_json(man_path) if os.path.exists(man_path) else {}
        pol = man.get("policies", man)
        models, nets = [], {}
        for kind in ("diffusion", "flow"):
            entry = pol.get(kind, {}) if isinstance(pol, dict) else {}
            fname = entry.get("file", f"{kind}_9.onnx")
            path = os.path.join(d, os.path.basename(fname))
            if not os.path.exists(path):
                raise FileNotFoundError(f"model file missing: {path}")
            sha = sha256_file(path)
            want = entry.get("sha256")
            models.append({"policy": kind, "file": os.path.basename(path), "sha256": sha,
                           "sha256_ok": (want == sha) if want else None,
                           "params": entry.get("parameters", entry.get("params")), "opset": entry.get("opset"),
                           "run_id": entry.get("run_id"), "updates": entry.get("updates"),
                           "stub": bool(man.get("stub", False)), "bytes": os.path.getsize(path)})
            nets[kind] = open_net(path)
        return man, models, nets

    def _training_facts(self):
        """Model and data facts shown on the page, read from the model manifest and the data manifest (never typed)."""
        pol = self.manifest.get("policies", {}) if isinstance(self.manifest, dict) else {}
        out = {"source": "models/model_manifest_9.json, data_manifest_pusht_9.json"}
        for kind in ("diffusion", "flow"):
            e = pol.get(kind, {})
            out[kind] = {k: e.get(k) for k in ("parameters", "updates", "lr", "seed", "run_id")}
        dm = os.path.join(HERE, "data_manifest_pusht_9.json")
        if os.path.exists(dm):
            sp = self._load_json(dm).get("split", {})
            out["trainEpisodes"], out["heldoutEpisodes"] = sp.get("n_train_episodes"), sp.get("n_test_episodes")
        out["selection"] = self.manifest.get("selection") if isinstance(self.manifest, dict) else None
        out["stub"] = bool(self.manifest.get("stub", False)) if isinstance(self.manifest, dict) else False
        return out

    def _load_presets(self, path):
        if path and os.path.exists(path):
            data = self._load_json(path)
            pres = data.get("presets", data)
            for p in pres:
                p.setdefault("provisional", False)
            return pres
        # Provisional defaults until the DESIGN 10.5 rule has been applied to the Mac classroom tables.
        out = []
        for stage, pre, dist in (("generate", "G", None), ("disturb", "D", {"preset": "P3", "at": T_DISTURB}),
                                 ("compare", "C", None)):
            for i in range(3):
                seed = 100000 + i
                out.append({"id": f"{pre}{i + 1}", "stage": stage, "label": f"Start {i + 1}",
                            "start": {"seed": seed}, "noiseSeed": seed, "disturbance": dist,
                            "note": "provisional start (presets not yet chosen from the classroom tables)",
                            "provisional": True})
        return out

    def preset(self, pid):
        for p in self.presets:
            if p["id"] == pid:
                return p
        raise ValueError("unknown preset %r" % pid)

    def net(self, kind):
        return self.nets[kind]

    # ---------------------------------------------------------------- messages
    def handle(self, msg):
        t0 = time.perf_counter()
        mid = msg.get("id") if isinstance(msg, dict) else None
        try:
            with self.lock:
                rep = self._dispatch(msg)
        except Exception as e:                       # every failure becomes an error reply
            rep = {"type": "error", "msg": "%s: %s" % (type(e).__name__, e)}
        rep["id"] = mid
        rep["server_ms"] = round(1e3 * (time.perf_counter() - t0), 3)
        return rep

    def _session(self, sid, create=False):
        now = time.time()
        for k in [k for k, s in self.sessions.items() if now - s["used"] > IDLE_S]:
            del self.sessions[k]
        if not isinstance(sid, str) or not (4 <= len(sid) <= 64):
            raise ValueError("session id must be a string of 4-64 characters")
        s = self.sessions.get(sid)
        if s is None:
            if not create:
                raise ValueError("unknown session (reset first)")
            s = {"run": None, "used": now}
            self.sessions[sid] = s
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        s["used"] = now
        self.sessions.move_to_end(sid)
        return s

    def _dispatch(self, m):
        if not isinstance(m, dict):
            raise ValueError("message must be a JSON object")
        cmd = m.get("cmd")
        if cmd == "hello":
            if m.get("protocol") != PROTOCOL:
                raise ValueError("protocol %r not supported (this service speaks %d)" % (m.get("protocol"), PROTOCOL))
            return {"type": "hello", "protocol": PROTOCOL, "server": self.info, "models": self.models,
                    "presets": self.presets, "tables": self.tables, "limits": LIMITS, "training": self.training}
        if cmd == "reset":
            s = self._session(m.get("session"), create=True)
            run = Run(self, m.get("run") or {})
            s["run"] = run
            return {"type": "run", "runId": run.id, "config": run.config,
                    "arms": [{"state": a.states[0].tolist(), "cond": cond_of([a.states[0], a.states[0]]).tolist(),
                              "events": ev} for a, ev in zip(run.arms, run.reset_events)]}
        if cmd in ("plan", "step", "debug"):
            s = self._session(m.get("session"))
            run = s["run"]
            if run is None:
                raise ValueError("no run in this session (reset first)")
            if cmd == "debug":
                return {"type": "debug", "runId": run.id, "arms": [{
                    "cond": None if a.last_cond is None else a.last_cond.tolist(),
                    "in_sha256": hashlib.sha256(a.net.last_in).hexdigest() if a.net.last_in else None,
                    "out_sha256": hashlib.sha256(a.net.last_out).hexdigest() if a.net.last_out else None,
                    "evals": a.evals_total, "plans": a.r, "sub": a.sub} for a in run.arms]}
            if cmd == "plan":
                rep = run.frames(0, plan_only=True)
            else:
                n = m.get("n", 1)
                if not isinstance(n, int) or not 1 <= n <= 10:
                    raise ValueError("n must be an integer 1..10")
                mouse = m.get("mouse")
                if mouse is not None and not isinstance(mouse, dict):
                    raise ValueError("mouse must be null or {down, x, y}")
                rep = run.frames(n, mouse)
            rep["runId"] = run.id
            return rep
        raise ValueError("unknown cmd %r" % cmd)


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3, cwd=HERE).stdout.strip()
    except Exception:
        return ""


def server_info():
    import onnxruntime
    import pymunk
    git = _sh(["git", "rev-parse", "--short=12", "HEAD"])
    if git and _sh(["git", "status", "--porcelain", "--", "."]):
        git += "+local changes"
    cpu = _sh(["sysctl", "-n", "machdep.cpu.brand_string"]) if sys.platform == "darwin" else platform.processor()
    model = _sh(["sysctl", "-n", "hw.model"]) if sys.platform == "darwin" else ""
    # deliberately no host name or user name: the machine is described by its hardware only
    machine = " ".join(x for x in (model, cpu, platform.system(), platform.machine()) if x)
    return {"git": git or "unknown", "backend": BACKEND,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pymunk": pymunk.version,
                         "chipmunk": pymunk.chipmunk_version.split("-")[0], "onnxruntime": onnxruntime.__version__},
            "machine": machine, "cpu": cpu}


# ================================================================ HTTP transport
def make_handler(service, page_path, port_ref):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "pusht-lab/1"
        quiet = False

        def log_message(self, fmt, *args):
            if not Handler.quiet:
                sys.stderr.write("serve.py %s\n" % (fmt % args))

        def _allowed_origins(self):
            p = port_ref[0]
            return {"null", f"http://127.0.0.1:{p}", f"http://localhost:{p}"}

        def _host_ok(self):
            p = port_ref[0]
            return self.headers.get("Host", "") in (f"127.0.0.1:{p}", f"localhost:{p}")

        def _send(self, code, body, ctype, origin=None, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self):
            if not self._host_ok():
                return self._send(403, b"forbidden host\n", "text/plain")
            path = self.path.split("?", 1)[0]
            if path in ("/", "/pusht_lab_9.html"):
                if not os.path.exists(page_path):
                    return self._send(404, b"page not built: run pusht_lab_build_9.py\n", "text/plain")
                with open(page_path, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if path == "/favicon.ico":
                return self._send(204, b"", "text/plain")
            return self._send(404, b"not found\n", "text/plain")

        def do_OPTIONS(self):
            origin = self.headers.get("Origin")
            if origin not in self._allowed_origins():
                return self._send(403, b"", "text/plain")
            return self._send(204, b"", "text/plain", origin, {
                "Access-Control-Allow-Methods": "POST", "Access-Control-Allow-Headers": "Content-Type",
                "Access-Control-Allow-Private-Network": "true", "Access-Control-Max-Age": "600"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if 0 < length <= 1 << 20 else b""
            if self.path != "/api":
                return self._send(404, b"not found\n", "text/plain")
            if origin not in self._allowed_origins():
                return self._send(403, b'{"type":"error","msg":"origin not allowed"}', "application/json")
            try:
                msg = json.loads(body.decode("utf-8"))
            except Exception:
                msg = None
            rep = service.handle(msg) if msg is not None else {"type": "error", "msg": "body is not JSON"}
            out = json.dumps(rep, separators=(",", ":"), allow_nan=False).encode("utf-8")
            return self._send(200, out, "application/json", origin)

    return Handler


def probe_existing(port):
    """If a serve.py already answers on the port, return its hello reply."""
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api", data=b'{"cmd":"hello","protocol":1}',
                                     headers={"Content-Type": "text/plain", "Origin": "null"})
        with urllib.request.urlopen(req, timeout=1.5) as r:
            rep = json.loads(r.read())
            return rep if rep.get("type") == "hello" else None
    except Exception:
        return None


def run_check(service, port):
    """Rehearsal check: models and hashes, one plan per policy, one 20-step rollout, timings. Exit code 0/1."""
    ok = True
    info = service.info
    print(f"serve.py --check  protocol {PROTOCOL}  backend: {info['backend']}")
    print(f"  git {info['git']}  machine: {info['machine']}")
    print("  versions: " + ", ".join(f"{k} {v}" for k, v in info["versions"].items()))
    for m in service.models:
        flag = {True: "sha256 matches manifest", False: "SHA256 MISMATCH", None: "no sha256 in manifest"}[m["sha256_ok"]]
        print(f"  model {m['policy']:9s} {m['file']} {m['bytes'] / 1e6:.1f} MB  {m['sha256'][:12]}  {flag}"
              + ("  [STUB network]" if m["stub"] else ""))
        if m["sha256_ok"] is False:
            ok = False
    existing = probe_existing(port)
    if existing:
        print(f"  note: a serve.py is already running on port {port} (git {existing['server']['git']})")
    for pol, K in (("diffusion", 10), ("flow", 10)):
        rep = service.handle({"cmd": "reset", "session": "check-" + pol, "run": {
            "stage": "generate", "start": {"seed": 100000}, "arms": [{"policy": pol, "K": K, "Ta": 8}]}})
        if rep["type"] != "run":
            print("  FAIL reset:", rep.get("msg"))
            return 1
        ms = []
        for i in range(5):                     # warm-up included; report the median of the later ones
            service.handle({"cmd": "reset", "session": "check-" + pol, "run": {
                "stage": "generate", "start": {"seed": 100000 + i}, "arms": [{"policy": pol, "K": K, "Ta": 8}]}})
            p = service.handle({"cmd": "plan", "session": "check-" + pol})
            plan = [e for e in p["arms"][0]["events"] if e["type"] == "plan"]
            if not plan:
                print("  FAIL: no plan event")
                return 1
            ms.append(plan[0]["ms"])
        med = sorted(ms[1:])[len(ms[1:]) // 2]
        print(f"  plan {pol:9s} K={K}: {med:.1f} ms median (evals {plan[0]['evals']}), first {ms[0]:.1f} ms")
        if med > 50:
            print("  WARNING: plan slower than 50 ms")
    # 20 control steps, twice: bitwise repeatable
    finals = []
    for rep_i in range(2):
        service.handle({"cmd": "reset", "session": "check-roll", "run": {
            "stage": "compare", "start": {"seed": 100000}, "arms": [{"policy": "diffusion", "K": 10, "Ta": 8},
                                                                     {"policy": "flow", "K": 10, "Ta": 8}]}})
        t0 = time.perf_counter()
        sts = [[], []]
        for _ in range(20):
            f = service.handle({"cmd": "step", "session": "check-roll", "n": 10})
            if f["type"] != "frames":
                print("  FAIL step:", f.get("msg"))
                return 1
            for i in range(2):
                sts[i] += f["arms"][i]["states"]
        dt = time.perf_counter() - t0
        finals.append(json.dumps(sts))
        if rep_i == 0:
            print(f"  rollout 20 control steps x 2 arms: {1e3 * dt:.0f} ms wall; final states "
                  f"{[round(v, 2) for v in sts[0][-1]]} | {[round(v, 2) for v in sts[1][-1]]}")
    same = finals[0] == finals[1]
    print(f"  rollout repeatable bitwise: {same}")
    ok = ok and same
    print("check " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="CS 549 Lab B live service (PushT, local physics + ONNX)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--models", default=os.path.join(HERE, "models"))
    ap.add_argument("--presets", default=os.path.join(HERE, "results", "presets_9.json"))
    ap.add_argument("--tables", default=os.path.join(HERE, "results", "classroom_tables_9.json"))
    ap.add_argument("--page", default=os.path.join(HERE, "pusht_lab_9.html"))
    ap.add_argument("--check", action="store_true", help="load, plan, roll out, print timings, exit 0/1")
    ap.add_argument("--quiet", action="store_true", help="no request log")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        service = Service(a.models, a.presets, a.tables)
    except FileNotFoundError as e:
        print(f"serve.py: {e}\n  (models directory {a.models}; pass --models DIR)", file=sys.stderr)
        return 1
    if a.check:
        return run_check(service, a.port)
    port_ref = [a.port]
    handler = make_handler(service, a.page, port_ref)
    handler.quiet = a.quiet
    try:
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    except OSError:
        ex = probe_existing(a.port)
        if ex:
            print(f"serve.py is already running on http://127.0.0.1:{a.port}/ (git {ex['server']['git']}); "
                  "nothing to do.")
            return 0
        print(f"serve.py: port {a.port} is in use by another program; try --port", file=sys.stderr)
        return 1
    port_ref[0] = httpd.server_address[1]
    httpd.daemon_threads = True
    stub = any(m["stub"] for m in service.models)
    print(f"PushT lab service on http://127.0.0.1:{port_ref[0]}/  (ready in {time.perf_counter() - t0:.2f} s; "
          f"backend {BACKEND}{'; STUB networks' if stub else ''}). Ctrl-C stops it.", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
