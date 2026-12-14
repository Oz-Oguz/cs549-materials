"""Lab B shared policy code (numpy only): constants, normaliser, build_cond, schedule, grids,
stream-11 noise, the DDIM and Euler samplers, and the onnxruntime wrapper.

Binding spec: the design notes sections 2.4 (observation, action, normalisation), 2.6 (noise),
3.3 (schedule), 3.4 (samplers), 3.5 (ONNX signature). Imported by training (pusht_train_9.py),
evaluation (pusht_eval_9.py), export (pusht_export_9.py), serve.py, recording and the checks.
It imports numpy only at module level (onnxruntime is imported lazily by OrtNet); never torch,
gym_pusht, cv2 or pygame.

Conventions
-----------
* Raw state s = [agent x, agent y, block x, block y, block angle] in table units (512 = table
  width, x right, y down) and radians. Block x, y is the pymunk body origin.
* Per-frame observation o = [ax, ay, bx, by] min-max normalised to [-1, 1] with the statistics
  of the 176 TRAINING episodes only, followed by cos(angle), sin(angle) (6-D).
* cond = (o_{t-1}, o_t) flattened (12-D). At reset the history holds two copies of the first
  observation.
* Action chunk A_t: (16, 2) normalised absolute pusher targets. Chunk index j = 0 is aligned with
  observation frame t - 1, so j = 1 is the action for control step t. Executed: A_t[1 : 1 + Ta].
* Network: net(sample [B,16,2] float32, timestep [B] float32, cond [B,12] float32) -> [B,16,2].
  Diffusion: timestep = code index k in 0..99, output = predicted noise.
  Flow: timestep = 100 * tau with tau in [0, 1) (noise at tau = 0, data at tau = 1), output =
  predicted velocity A - eps.
* Sampler arithmetic is float64 in numpy; network inputs are cast to float32.
"""

import math

import numpy as np

# ----------------------------------------------------------------------------- constants
TP = 16            # prediction horizon (chunk length)
TO = 2             # observation frames
TA_DEFAULT = 8     # executed actions per plan (classroom default); Ta in {2, 8}
TA_CHOICES = (2, 8)
OBS_DIM = 6
COND_DIM = TO * OBS_DIM
ACT_DIM = 2
T_TRAIN = 100      # diffusion training steps (code indices 0..99; deck index = code + 1)
FLOW_TIME_SCALE = 100.0   # flow network time input = 100 * tau
STREAM_PUSHT = 11  # course generator stream for chunk noise (Lab A uses 1..5)
GOAL_POSE = (256.0, 256.0, math.pi / 4)
SUCCESS_THRESHOLD = 0.95
T_MAX = 300        # control steps per episode (30 s at 10 Hz)
POLICIES = ("diffusion", "flow")
K_CHOICES = {"diffusion": (1, 2, 5, 10, 20), "flow": (1, 2, 5, 10, 20)}
K_CLASSROOM = {"diffusion": (5, 10, 20), "flow": (1, 2, 5, 10, 20)}
K_DEFAULT = 10

# Normalisation statistics over the 176 training episodes only (data_manifest_pusht_9.json,
# "normalisation_train_split"; pusht_tests_9.py recomputes them from the training split and
# checks that the held-out episodes would change them, i.e. that nothing leaked).
OBS_MIN = np.array([13.45642375946045, 32.93829345703125, 57.47176742553711, 108.27995300292969])
OBS_MAX = np.array([486.4609680175781, 510.9578857421875, 439.9153137207031, 485.6640930175781])
ACT_MIN = np.array([12.0, 25.0])
ACT_MAX = np.array([511.0, 511.0])
RANGE_EPS = 1e-4   # Chi et al.'s 'limits' mode: a range below this is treated as 2 (identity scale)


def _scale_offset(lo, hi):
    rng = hi - lo
    rng = np.where(rng < RANGE_EPS, 2.0, rng)
    scale = 2.0 / rng
    return scale, -1.0 - scale * lo


OBS_SCALE, OBS_OFFSET = _scale_offset(OBS_MIN, OBS_MAX)
ACT_SCALE, ACT_OFFSET = _scale_offset(ACT_MIN, ACT_MAX)


# ----------------------------------------------------------------------------- normaliser
def normalise_positions(p):
    """Agent and block positions (..., 4) in table units -> [-1, 1] (not clamped)."""
    return np.asarray(p, dtype=np.float64) * OBS_SCALE + OBS_OFFSET


def denormalise_positions(z):
    return (np.asarray(z, dtype=np.float64) - OBS_OFFSET) / OBS_SCALE


def normalise_action(a):
    """Pusher targets (..., 2) in table units -> [-1, 1] (not clamped)."""
    return np.asarray(a, dtype=np.float64) * ACT_SCALE + ACT_OFFSET


def denormalise_action(z):
    """Normalised targets (..., 2) -> table units."""
    return (np.asarray(z, dtype=np.float64) - ACT_OFFSET) / ACT_SCALE


def obs_features(state):
    """Raw states (..., 5) -> per-frame observations (..., 6) = [norm ax, ay, bx, by, cos, sin]."""
    s = np.asarray(state, dtype=np.float64)
    return np.concatenate([normalise_positions(s[..., :4]), np.cos(s[..., 4:5]), np.sin(s[..., 4:5])], axis=-1)


def cond_from_pairs(prev_state, cur_state):
    """Vectorised conditioning: raw states (..., 5) at t-1 and t -> cond (..., 12) float32.
    build_cond and the training windows both go through this function."""
    return np.concatenate([obs_features(prev_state), obs_features(cur_state)], axis=-1).astype(np.float32)


def build_cond(history):
    """The one conditioning function (DESIGN 2.4). history: sequence of raw states (oldest
    first, at least one). Uses the last two; a single state is duplicated (reset rule).
    Returns float32 (12,)."""
    h = np.asarray(history, dtype=np.float64).reshape(-1, 5)
    if len(h) == 0:
        raise ValueError("history needs at least one state")
    prev = h[-2] if len(h) >= 2 else h[-1]
    return cond_from_pairs(prev, h[-1])


def executed_slice(chunk, ta):
    """The executed part of a chunk: A[1 : 1 + Ta] (index 0 belongs to observation t - 1)."""
    if ta not in TA_CHOICES:
        raise ValueError(f"Ta must be one of {TA_CHOICES}")
    return np.asarray(chunk)[..., 1:1 + ta, :]


# ----------------------------------------------------------------------------- schedule
def alpha_bar_fn(s):
    return math.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2


def make_betas(T=T_TRAIN):
    """squaredcos_cap_v2 (diffusers betas_for_alpha_bar): beta_i = min(1 - f((i+1)/T)/f(i/T), 0.999)."""
    return np.array([min(1 - alpha_bar_fn((i + 1) / T) / alpha_bar_fn(i / T), 0.999) for i in range(T)], dtype=np.float64)


BETAS = make_betas()
ALPHAS = 1.0 - BETAS
ABAR = np.cumprod(ALPHAS)     # code indices 0..99; ABAR[0] = 0.999369, ABAR[99] = 2.4286e-7


def ddim_timesteps(K, spacing="trailing"):
    """Network time inputs (code indices, descending) for a K-step DDIM sampler.
    trailing (classroom): deck tau = {100/K, ..., 100}, code = deck - 1, e.g. K = 10 -> 99, 89, ..., 9.
    leading (diagnostic only): (arange(K) * (100 // K)) reversed, e.g. K = 10 -> 90, 80, ..., 0."""
    K = int(K)
    if K < 1 or T_TRAIN % K:
        raise ValueError("K must divide 100")
    if spacing == "trailing":
        return [T_TRAIN - (T_TRAIN // K) * i - 1 for i in range(K)]
    if spacing == "leading":
        return [(T_TRAIN // K) * i for i in range(K)][::-1]
    raise ValueError("spacing must be 'trailing' or 'leading'")


def ddim_coefficients(K, spacing="trailing"):
    """Per iteration: (t, abar_t, abar_prev); abar_prev = 1 after the last entry."""
    taus = ddim_timesteps(K, spacing)
    out = []
    for i, t in enumerate(taus):
        abp = ABAR[taus[i + 1]] if i + 1 < K else 1.0
        out.append((t, float(ABAR[t]), float(abp)))
    return out


def euler_times(K):
    """Flow times tau_j = j / K, j = 0..K-1 (noise at tau = 0)."""
    K = int(K)
    if K < 1:
        raise ValueError("K must be >= 1")
    return [j / K for j in range(K)]


def deck_labels(policy, K, spacing="trailing"):
    """What the page prints per iteration: deck indices (100 ... 10) for DDIM, tau (0 ... 0.9) for Euler."""
    if policy == "diffusion":
        return [t + 1 for t in ddim_timesteps(K, spacing)]
    return euler_times(K)


def net_times(policy, K, spacing="trailing"):
    """Network time inputs per iteration (float)."""
    if policy == "diffusion":
        return [float(t) for t in ddim_timesteps(K, spacing)]
    return [FLOW_TIME_SCALE * tau for tau in euler_times(K)]


# ----------------------------------------------------------------------------- noise (course generator)
M32 = 0xFFFFFFFF
_U = np.uint64
_MASK = _U(M32)


def _u64(v):
    return np.asarray(v, dtype=np.uint64)


def _imul(a, b):
    return (_u64(a) * _u64(b)) & _MASK      # both < 2**32: the product fits in 64 bits


def seed32(s, t, k):
    """Lab A's seed32 (diffusion_lab_core_9.js): uint32 hash of three integers (vectorised)."""
    s, t, k = (_u64(np.asarray(v, dtype=np.int64) & M32) for v in (s, t, k))
    return (_imul((s + _U(1)) & _MASK, 0x9E3779B1) ^ _imul((t + _U(1)) & _MASK, 0x85EBCA6B)
            ^ _imul((k + _U(1)) & _MASK, 0xC2B2AE35)) & _MASK


def _uniforms(keys, n):
    a = _u64(keys) & _MASK
    out = np.empty(a.shape + (n,))
    for j in range(n):
        a = (a + _U(0x6D2B79F5)) & _MASK
        t = _imul(a ^ (a >> _U(15)), a | _U(1))
        t = t ^ ((t + _imul(t ^ (t >> _U(7)), t | _U(61))) & _MASK)
        out[..., j] = ((t ^ (t >> _U(14))) & _MASK).astype(np.float64) / 4294967296.0
    return out


def normals_at(keys):
    """Lab A's normalsAt: two normals per key from mulberry32(key), Box-Muller cosine branch."""
    u = _uniforms(keys, 4)
    out = np.empty(u.shape[:-1] + (2,))
    out[..., 0] = np.sqrt(-2.0 * np.log(1.0 - u[..., 0])) * np.cos(2 * np.pi * u[..., 1])
    out[..., 1] = np.sqrt(-2.0 * np.log(1.0 - u[..., 2])) * np.cos(2 * np.pi * u[..., 3])
    return out


def noise(stream, seed, particle, index):
    """Lab A's noise(stream, seed, particle, index): key = seed32(seed32(seed, stream, 0), particle, index)."""
    return normals_at(seed32(seed32(seed, stream, 0), particle, index))


def chunk_noise(noise_seed, r):
    """Initial chunk noise eps0 (16, 2) for plan number r: row j = noise(11, noiseSeed, r, j).
    noise_seed and r may be arrays of equal shape (B,), giving (B, 16, 2)."""
    s = np.asarray(noise_seed, dtype=np.int64)
    rr = np.asarray(r, dtype=np.int64)
    j = np.arange(TP, dtype=np.int64)
    return noise(STREAM_PUSHT, s[..., None], rr[..., None], j)


NOISE_SEED_OTHER = 9
HELDOUT_NOISE_BASE = 300000


def default_noise_seed(start):
    """DESIGN 2.6: the start seed for seeded starts, 300000 + e for held-out start e, 9 otherwise.
    start: {"seed": n} | {"heldout": e} | anything else."""
    if isinstance(start, dict):
        if "seed" in start:
            return int(start["seed"])
        if "heldout" in start:
            return HELDOUT_NOISE_BASE + int(start["heldout"])
    return NOISE_SEED_OTHER


# ----------------------------------------------------------------------------- samplers
def _call(net, x, t, cond):
    B = x.shape[0]
    out = net(np.ascontiguousarray(x, dtype=np.float32), np.full((B,), t, dtype=np.float32),
              np.ascontiguousarray(cond, dtype=np.float32))
    return np.asarray(out, dtype=np.float64)


def _batch(eps0, cond):
    eps0 = np.asarray(eps0, dtype=np.float64)
    cond = np.asarray(cond, dtype=np.float32)
    single = eps0.ndim == 2
    if single:
        eps0, cond = eps0[None], cond[None]
    if eps0.shape[1:] != (TP, ACT_DIM) or cond.shape != (eps0.shape[0], COND_DIM):
        raise ValueError(f"eps0 must be (B,{TP},{ACT_DIM}) and cond (B,{COND_DIM})")
    return eps0, cond, single


def sample_ddim(net, cond, eps0, K, spacing="trailing", record=True):
    """Deterministic DDIM (eta = 0) with x0 clipping (DESIGN 3.4). cond (12,) or (B, 12), eps0
    (16, 2) or (B, 16, 2). record=True: dict with chunk (final clean chunk, normalised), traj (K+1
    iterates, traj[0] = eps0, traj[K] = chunk), pred (K predicted clean chunks, clipped), net_t
    (network time inputs), deck (deck labels); record=False: the chunk only."""
    x, cond, single = _batch(eps0, cond)
    traj, pred = [x.copy()], []
    coefs = ddim_coefficients(K, spacing)
    for t, ab, abp in coefs:
        e = _call(net, x, t, cond)
        x0h = np.clip((x - math.sqrt(1.0 - ab) * e) / math.sqrt(ab), -1.0, 1.0)
        x = x0h if abp == 1.0 else math.sqrt(abp) * x0h + math.sqrt(1.0 - abp) * e
        traj.append(x.copy())
        pred.append(x0h)
    return _pack(x, traj, pred, [float(c[0]) for c in coefs], deck_labels("diffusion", K, spacing), single, record)


def sample_euler(net, cond, eps0, K, record=True):
    """Euler integration of the flow from tau = 0 (noise) to tau = 1 (data), final clip (DESIGN 3.4).
    pred[j] = A^tau + (1 - tau) v (clipped) is the displayed clean-chunk estimate."""
    A, cond, single = _batch(eps0, cond)
    traj, pred, ts = [A.copy()], [], []
    for tau in euler_times(K):
        v = _call(net, A, FLOW_TIME_SCALE * tau, cond)
        pred.append(np.clip(A + (1.0 - tau) * v, -1.0, 1.0))
        A = A + (1.0 / K) * v
        traj.append(A.copy())
        ts.append(FLOW_TIME_SCALE * tau)
    A = np.clip(A, -1.0, 1.0)
    traj[-1] = A.copy()
    return _pack(A, traj, pred, ts, deck_labels("flow", K), single, record)


def _pack(x, traj, pred, ts, deck, single, record):
    if not record:
        return x[0] if single else x
    traj, pred = np.stack(traj), np.stack(pred)
    if single:
        x, traj, pred = x[0], traj[:, 0], pred[:, 0]
    return {"chunk": x, "traj": traj, "pred": pred, "net_t": ts, "deck": deck}


def sample(policy, net, cond, eps0, K, spacing="trailing", record=True):
    if policy == "diffusion":
        return sample_ddim(net, cond, eps0, K, spacing, record)
    if policy == "flow":
        return sample_euler(net, cond, eps0, K, record)
    raise ValueError(f"policy must be one of {POLICIES}")


# ----------------------------------------------------------------------------- onnxruntime
class OrtNet:
    """onnxruntime CPU session with the DESIGN 3.5 signature; one intra- and one inter-op thread
    by default. Callable as net(sample, timestep, cond) -> float32 [B, 16, 2]."""

    def __init__(self, path, threads=1):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        self.path = str(path)
        self.session = ort.InferenceSession(self.path, sess_options=so, providers=["CPUExecutionProvider"])
        self.calls = 0

    def __call__(self, sample, timestep, cond):
        self.calls += 1
        return self.session.run(["out"], {"sample": np.ascontiguousarray(sample, dtype=np.float32),
                                          "timestep": np.ascontiguousarray(timestep, dtype=np.float32),
                                          "cond": np.ascontiguousarray(cond, dtype=np.float32)})[0]


class Policy:
    """One policy arm: network + sampler settings. plan() returns everything a page or an
    evaluation needs, in normalised units and in table units."""

    def __init__(self, policy, net, K=K_DEFAULT, spacing="trailing"):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if policy == "diffusion":
            ddim_timesteps(K, spacing)   # validates K
        self.policy, self.net, self.K, self.spacing = policy, net, int(K), spacing

    @property
    def sampler(self):
        return "ddim" if self.policy == "diffusion" else "euler"

    def plan_batch(self, cond, eps0, record=False):
        """cond (B, 12), eps0 (B, 16, 2) -> normalised chunks (B, 16, 2) (or the record dict)."""
        return sample(self.policy, self.net, cond, eps0, self.K, self.spacing, record)

    def plan(self, history, noise_seed, r):
        """One plan from a raw-state history: dict with cond, noise (normalised), traj and pred
        in table units ((K+1)x16x2, Kx16x2), chunk (16x2 normalised), targets (16x2 table units),
        net_t, deck labels and evals."""
        cond = build_cond(history)
        eps0 = chunk_noise(noise_seed, r)
        rec = self.plan_batch(cond, eps0, record=True)
        return {"cond": cond, "noise": eps0, "chunk": rec["chunk"], "targets": denormalise_action(rec["chunk"]),
                "traj": denormalise_action(rec["traj"]), "pred": denormalise_action(rec["pred"]),
                "net_t": rec["net_t"], "deck": deck_labels(self.policy, self.K, self.spacing), "evals": self.K,
                "sampler": self.sampler}
