"""Lab B physics engine (pymunk + shapely only): gym-pusht 0.1.8's PushT scene rebuilt without
gym_pusht, gymnasium, cv2 or pygame, with 100 Hz substep access, the three start recipes, the
place disturbance and a mouse joint.

Binding spec: the design notes sections 2.2 (frames, timing), 2.3 (starts), 6 (place event,
presets, mouse nudge), 9.1 (engine). pusht_tests_9.py checks it bitwise against gym-pusht's
PushTEnv (F1) and against gym-pusht's reset(options={"reset_to_state": chi_sample(seed)}) (F2).

Attribution: the scene (walls, pusher, T geometry and mass, PD control law, coverage rule) is
reproduced from gym-pusht 0.1.8, gym_pusht/envs/pusht.py, Copyright the Hugging Face team,
Apache License 2.0 (https://github.com/huggingface/gym-pusht), itself derived from Chi et al.'s
Diffusion Policy PushT environment (MIT). Operation order is kept identical so that results are
bitwise equal.

Public API (used by evaluation, serve.py, recording and checks; keep stable):
    eng = PushTEngine()
    eng.start_seeded(seed) -> state      Chi's legacy test reset (RandomState sample; position,
                                         then angle, then one 0.01 s step)
    eng.start_state(state5) -> state     recorded-state recipe: angle BEFORE position, cache_bb,
                                         no physics step
    eng.start_heldout(e) -> state        start_state(first frame of held-out episode e), e = 0..29
                                         indexes HELDOUT_EPISODES (sorted dataset episode ids)
    eng.step_substeps(n, target) -> (n, 5) substates after each 0.01 s substep
    eng.step_action(target) -> ((10, 5) substates, coverage)   one control step (gym's env.step)
    eng.place(dx, dy, dth) -> (applied, reason)   instant pose change (rotate about CoG, then
                                         translate the CoG); rejected (reason str) on overlap
    eng.place_preset(name) -> dict       P1 "shove" / P2 "twist" / P3 "side shove" (candidate, Q2):
                                         {preset, applied, reason, before, after, delta[, tried]}
    eng.grab(x, y) -> bool, eng.drag(x, y), eng.release()   mouse PivotJoint (live only)
    eng.coverage() -> float              gym-pusht's coverage
    eng.read_state() -> (5,) float64     [ax, ay, bx, by, angle mod 2 pi]
States are float64 numpy arrays; positions in table units, angle in radians.
"""

import json
import math
import os

import numpy as np
import pymunk
import shapely.geometry as sg
from pymunk.vec2d import Vec2d

GOAL_POSE = np.array([256, 256, np.pi / 4])
SUCCESS_THRESHOLD = 0.95
K_P, K_V = 100, 20
CONTROL_HZ = 10
DT = 0.01
SUBSTEPS = int(1 / (DT * CONTROL_HZ))      # 10
# The T in body coordinates, in pymunk's vertex order (as get_vertices() returns them).
T_BAR = [(-60.0, 0.0), (60.0, 0.0), (60.0, 30.0), (-60.0, 30.0)]
T_STEM = [(-15.0, 30.0), (15.0, 30.0), (15.0, 120.0), (-15.0, 120.0)]
T_COG = (0.0, 45.0)
AGENT_RADIUS = 15
MOUSE_MAX_FORCE = 3000.0
PRESETS = {
    "P1": {"label": "shove", "kind": "shove", "distance": 60.0},
    "P2": {"label": "twist", "kind": "twist", "dth": math.pi / 4},
    # Candidate replacement for P1 (review finding 2, instructor question Q2; not used by the page
    # until chosen): 60 units perpendicular to the goal->block direction, on the side away from the
    # pusher, falling back to the other side if that pose overlaps.
    "P3": {"label": "side shove", "kind": "side_shove", "distance": 60.0},
}
DISTURB_AT_DEFAULT = 26
HELDOUT_STARTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heldout_starts_pusht_9.json")


def chi_sample(seed):
    """Chi et al.'s test start sample (pusht_env.py reset, legacy_test=True): RandomState(seed) ->
    [randint(50,450), randint(50,450), randint(100,400), randint(100,400), randn()*2pi - pi]."""
    rs = np.random.RandomState(seed=int(seed))
    return np.array([rs.randint(50, 450), rs.randint(50, 450), rs.randint(100, 400), rs.randint(100, 400),
                     rs.randn() * 2 * np.pi - np.pi])


_HELDOUT = None


def heldout_starts():
    """{"episodes": [...30 dataset ids], "states": [[5] x 30]} from heldout_starts_pusht_9.json."""
    global _HELDOUT
    if _HELDOUT is None:
        with open(HELDOUT_STARTS_FILE) as f:
            _HELDOUT = json.load(f)
    return _HELDOUT


def tee_world_polygons(pose):
    """The two T rectangles in table units for pose (x, y, angle) (x, y = body origin), pymunk order."""
    x, y, th = (float(v) for v in pose)
    c, s = math.cos(th), math.sin(th)
    return [[(x + c * px - s * py, y + s * px + c * py) for px, py in P] for P in (T_BAR, T_STEM)]


def _goal_body(pose):
    # gym-pusht's get_goal_pose_body, including its assignment order
    body = pymunk.Body(1, pymunk.moment_for_box(1, (50, 100)))
    body.position = pose[:2].tolist()
    body.angle = pose[2]
    return body


def _to_shapely(body, shapes):
    geoms = []
    for shape in shapes:
        verts = [body.local_to_world(v) for v in shape.get_vertices()]
        verts += [verts[0]]
        geoms.append(sg.Polygon(verts))
    return sg.MultiPolygon(geoms)


class PushTEngine:
    def __init__(self):
        self.goal_pose = GOAL_POSE.copy()
        self._setup()

    # ------------------------------------------------------------------ scene (gym-pusht _setup order)
    def _setup(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0.0
        walls = [self._segment((5, 506), (5, 5), 2), self._segment((5, 5), (506, 5), 2),
                 self._segment((506, 5), (506, 506), 2), self._segment((5, 506), (506, 506), 2)]
        self.space.add(*walls)
        self.walls = walls
        self.agent = self._circle((256, 400), AGENT_RADIUS)
        self.block, self.block_shapes = self._tee((256, 300), 0)
        self.goal_pose = GOAL_POSE.copy()
        self._handler = self.space.add_collision_handler(0, 0)
        self._handler.post_solve = self._count_contacts
        self.n_contact_points = 0
        self.target = None
        self._mouse = None          # (kinematic body, joint)
        self._mouse_target = None
        self._goal_geom = None

    def _count_contacts(self, arbiter, space, data):
        self.n_contact_points += len(arbiter.contact_point_set.points)

    def _segment(self, a, b, radius):
        return pymunk.Segment(self.space.static_body, a, b, radius)

    def _circle(self, position, radius):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position
        body.friction = 1          # as gym-pusht (a plain attribute on the body; no physical effect)
        shape = pymunk.Circle(body, radius)
        self.space.add(body, shape)
        return body

    def _tee(self, position, angle, scale=30):
        mask = pymunk.ShapeFilter.ALL_MASKS()
        mass, length = 1, 4
        v1 = [(-length * scale / 2, scale), (length * scale / 2, scale), (length * scale / 2, 0), (-length * scale / 2, 0)]
        inertia1 = pymunk.moment_for_poly(mass, vertices=v1)
        v2 = [(-scale / 2, scale), (-scale / 2, length * scale), (scale / 2, length * scale), (scale / 2, scale)]
        inertia2 = pymunk.moment_for_poly(mass, vertices=v1)   # sic (gym-pusht uses v1 twice)
        body = pymunk.Body(mass, inertia1 + inertia2)
        s1, s2 = pymunk.Poly(body, v1), pymunk.Poly(body, v2)
        s1.filter = pymunk.ShapeFilter(mask=mask)
        s2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (s1.center_of_gravity + s2.center_of_gravity) / 2
        body.angle = angle
        body.position = position
        body.friction = 1
        self.space.add(body, s1, s2)
        return body, [s1, s2]

    def _cache_bb(self):
        for body in (self.agent, self.block):
            for shape in body.shapes:
                shape.cache_bb()

    # ------------------------------------------------------------------ starts
    def start_seeded(self, seed):
        """Seeded start (DESIGN 2.3 recipe 1) = gym-pusht reset(options={"reset_to_state": chi_sample(seed)})."""
        s = chi_sample(seed)
        self._setup()
        self.agent.position = list(s[:2])
        self.block.position = list(s[2:4])
        self.block.angle = s[4]
        self.space.step(DT)
        return self.read_state()

    def start_state(self, state):
        """Recorded-state start (DESIGN 2.3 recipe 2): fresh scene, agent position, block ANGLE
        before POSITION, cache_bb, no physics step."""
        s = np.asarray(state, dtype=np.float64)
        self._setup()
        self.agent.position = (float(s[0]), float(s[1]))
        self.block.angle = float(s[4])
        self.block.position = (float(s[2]), float(s[3]))
        self._cache_bb()
        return self.read_state()

    def start_heldout(self, e):
        """Held-out start e (0..29): recipe 2 on the first frame of dataset episode HELDOUT_EPISODES[e]."""
        h = heldout_starts()
        return self.start_state(h["states"][int(e)])

    def start(self, spec):
        """spec: {"seed": n} | {"heldout": e} | {"state": [5]}."""
        if "seed" in spec:
            return self.start_seeded(spec["seed"])
        if "heldout" in spec:
            return self.start_heldout(spec["heldout"])
        if "state" in spec:
            return self.start_state(spec["state"])
        raise ValueError("start must be {seed}, {heldout} or {state}")

    # ------------------------------------------------------------------ stepping
    def read_state(self):
        return np.array([*self.agent.position, *self.block.position, self.block.angle % (2 * np.pi)], dtype=np.float64)

    def step_substeps(self, n, target):
        """n substeps of 0.01 s toward pusher target (x, y) with gym-pusht's PD law; returns the
        (n, 5) states after each substep. A held mouse joint follows its drag target."""
        self.target = np.asarray(target, dtype=np.float64)
        out = np.empty((int(n), 5))
        for i in range(int(n)):
            if self._mouse is not None:
                mb = self._mouse[0]
                tgt = Vec2d(*self._mouse_target)
                mb.velocity = (tgt - mb.position) / DT
            acceleration = K_P * (self.target - self.agent.position) + K_V * (Vec2d(0, 0) - self.agent.velocity)
            self.agent.velocity += acceleration * DT
            self.space.step(DT)
            out[i] = self.read_state()
        return out

    def step_action(self, target):
        """One control step = gym-pusht env.step(target): 10 substeps, then coverage."""
        self.n_contact_points = 0
        sub = self.step_substeps(SUBSTEPS, target)
        return sub, self.coverage()

    def coverage(self):
        """gym-pusht's _get_coverage: area(T AND goal T) / area(goal T), shapely. The two
        rectangles are always taken in the order [bar, stem]; gym-pusht iterates body.shapes, a
        Python set whose order depends on object addresses, so its own value can differ from
        run to run in the last bit (|difference| <= 2e-16; pusht_tests_9.py checks both orders)."""
        if self._goal_geom is None:
            self._goal_geom = _to_shapely(_goal_body(self.goal_pose), self.block_shapes)
        block_geom = _to_shapely(self.block, self.block_shapes)
        return self._goal_geom.intersection(block_geom).area / self._goal_geom.area

    def cog_world(self):
        return np.array(self.block.local_to_world(self.block.center_of_gravity), dtype=np.float64)

    # ------------------------------------------------------------------ disturbance (DESIGN 6)
    def place(self, dx, dy, dth):
        """Instant pose change: rotate by dth about the CoG, then translate the CoG by (dx, dy);
        velocities zeroed, cache_bb. Rejected (pose restored, run continues undisturbed) if the
        new pose overlaps the pusher or a wall. Returns (applied, reason)."""
        old = (self.block.angle, Vec2d(*self.block.position), Vec2d(*self.block.velocity), self.block.angular_velocity)
        self.block.angle = old[0] + float(dth)                   # angle first: rotates about the CoG
        self.block.position = self.block.position + Vec2d(float(dx), float(dy))
        self.block.velocity = (0.0, 0.0)
        self.block.angular_velocity = 0.0
        self._cache_bb()
        reason = self._overlap()
        if reason is not None:
            self.block.angle = old[0]
            self.block.position = old[1]
            self.block.velocity = old[2]
            self.block.angular_velocity = old[3]
            self._cache_bb()
            return False, reason
        return True, None

    def _overlap(self):
        """Penetration test of the T against the pusher and the walls with pymunk's narrow phase
        (Shape.shapes_collide), which leaves the space's spatial index untouched, so a rejected
        event cannot change the later simulation."""
        others = [(sh, "overlaps pusher") for sh in self.agent.shapes] + [(w, "overlaps wall") for w in self.walls]
        for shape in self.block_shapes:
            for other, why in others:
                # Chipmunk reports contact points only for touching or overlapping shapes (pymunk
                # 6.11 gives the penetration depth as a positive distance here); touching is allowed
                cps = shape.shapes_collide(other)
                if any(abs(p.distance) > 1e-9 for p in cps.points):
                    return why
        return None

    def preset_delta(self, name):
        """(dx, dy, dth) of a preset at the current pose. P1: 60 units away from the goal's CoG
        (direction goal CoG -> block CoG; (1, 0) if closer than 1 unit). P2: +45 degrees."""
        p = PRESETS[name]
        if p["kind"] == "twist":
            return 0.0, 0.0, p["dth"]
        goal_cog = _goal_body(self.goal_pose).local_to_world(self.block.center_of_gravity)
        d = self.cog_world() - np.array(goal_cog, dtype=np.float64)
        n = float(np.hypot(*d))
        u = d / n if n >= 1.0 else np.array([1.0, 0.0])
        if p["kind"] == "side_shove":
            # P3: perpendicular to goal->block, sign chosen away from the pusher (first choice;
            # place_preset falls back to the other sign if this pose overlaps)
            perp = np.array([-u[1], u[0]])
            away = self.cog_world() - np.array(self.agent.position, dtype=np.float64)
            u = perp if float(perp @ away) >= 0.0 else -perp
        return float(u[0] * p["distance"]), float(u[1] * p["distance"]), 0.0

    def place_preset(self, name):
        dx, dy, dth = self.preset_delta(name)
        before = self.read_state()
        applied, reason = self.place(dx, dy, dth)
        tried = [[dx, dy, dth, reason]]
        if not applied and PRESETS[name]["kind"] == "side_shove":
            dx, dy = -dx, -dy                                  # P3 fallback: the other side
            applied, reason2 = self.place(dx, dy, dth)
            tried.append([dx, dy, dth, reason2])
            if not applied:
                reason = f"{reason}; other side: {reason2}"
        out = {"preset": name, "applied": applied, "reason": reason, "before": before.tolist(),
               "after": self.read_state().tolist(), "delta": [dx, dy, dth]}
        if len(tried) > 1:
            out["tried"] = tried
        return out

    # ------------------------------------------------------------------ mouse nudge (live only)
    def grab(self, x, y):
        """Attach a PivotJoint at world point (x, y) if it lies inside the T. Returns True on a hit."""
        if self._mouse is not None:
            self.release()
        p = Vec2d(float(x), float(y))
        if not any(shape.point_query(p).distance <= 0 for shape in self.block_shapes):
            return False
        mb = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        mb.position = p
        joint = pymunk.PivotJoint(mb, self.block, (0, 0), self.block.world_to_local(p))
        joint.max_force = MOUSE_MAX_FORCE
        self.space.add(mb, joint)
        self._mouse = (mb, joint)
        self._mouse_target = (float(x), float(y))
        return True

    def drag(self, x, y):
        if self._mouse is not None:
            self._mouse_target = (float(x), float(y))

    def release(self):
        if self._mouse is not None:
            self.space.remove(*self._mouse)
            self._mouse = None
            self._mouse_target = None

    @property
    def grabbing(self):
        return self._mouse is not None
