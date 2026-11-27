"""Non-ML rules R0-R11, S1 and T1 (Checklist task 03, Rasha). Definitions and reasons: models/RULES.md.

Every rule turns the first T steps of an attempt into one score (higher = more likely to fail). A rule has
    - a fixed formula on the shared prefix (features.build.load_prefix), the same inputs the ML models get;
    - a small grid of settings (e.g. the gripper width that counts as "closed"), chosen on training folds only;
    - a direction where the plan says directions are learned (signal rules), also chosen on training folds only.
The alarm threshold is not part of the rule: scripts/task03_rules.py sets it on validation folds (per task on
the real arm), exactly like the ML models.

Interface (used by the runner and the tests):
    rule.fit(P, train_rows, y_train, params, per_task) -> state     uses training rows only
    rule.score(state, P, rows) -> scores                             reads only rows' own prefixes (and,
                                                                     for S1, the stored training references)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- physical constants (fixed, not tuned)
CAN_OPEN_WIDTH = 0.07        # m: the gripper counts as "opened" once its finger gap has exceeded this
CAN_SHUT_WIDTH = 0.01        # m: finger gap below this = fully shut, nothing between the fingers
CAN_LIFT = 0.02              # m: the can counts as lifted 2 cm above its start height
CAN_NEAR = 0.05              # m: the gripper counts as "at the can" within 5 cm
CAN_CLOSE_LEVEL = 0.065      # m: default "closed" gap for compound rules (median of the R2 grid)
CAN_GAP_SCALE = 0.08         # m: widest finger gap (fixed scale, so one attempt's score never depends on others)
REAL_GAP_SCALE = 100.0       # SO-101 gripper range 0-100


# ================================================================ inputs
@dataclass
class Prefix:
    """The first `steps` steps of the development attempts still running at that time (one dataset and tier)."""
    dataset: str
    tier: str
    steps: int
    hz: int
    ids: np.ndarray
    X: np.ndarray                      # n x steps x C, from features.build.load_prefix
    channels: list
    task: np.ndarray                   # task name per attempt (one value on the Can)
    summaries: pd.DataFrame | None = None
    dtw: np.ndarray | None = None      # n x n DTW distances for S1 (only columns of successes are filled)
    cache: dict = field(default_factory=dict)

    def ch(self, name: str) -> np.ndarray:
        return self.X[:, :, self.channels.index(name)]

    def chs(self, prefix: str, idx) -> np.ndarray:
        return np.stack([self.ch(f"{prefix}{i}") for i in idx], axis=2)


# ================================================================ helpers
def auc(score: np.ndarray, y: np.ndarray) -> float:
    """ROC-AUC by ranks (ties count half); 0.5 when one class is missing."""
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return 0.5
    r = pd.Series(score).rank().to_numpy()
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def success_cdf(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Share of reference (training-success) values below x, ties counted half: how unusual x is for a success."""
    ref = np.sort(np.asarray(ref, float))
    if len(ref) == 0:
        return np.full(len(x), 0.5)
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + hi) / (2.0 * len(ref))


def threshold_at(succ_scores: np.ndarray, fa: float) -> float:
    """Lowest threshold with at most share `fa` of successes alarming, placed midway between two score values.

    Midway means `score > thr` and `score >= thr` give the same alarms, whatever convention a reader uses.
    With no successes there is nothing to set it on, so the caller must fall back (returns NaN).
    """
    s = np.asarray(succ_scores, float)
    if len(s) == 0:
        return float("nan")
    u = np.unique(s)
    cands = np.concatenate([[u[0] - 1.0], (u[:-1] + u[1:]) / 2, [u[-1] + 1.0]])
    fpr = np.array([(s > c).mean() for c in cands])
    return float(cands[np.argmax(fpr <= fa + 1e-12)])


def first_true(mask: np.ndarray) -> np.ndarray:
    """Index of the first True per row, -1 if none."""
    any_ = mask.any(1)
    return np.where(any_, mask.argmax(1), -1)


def longest_run(mask: np.ndarray) -> np.ndarray:
    """Longest run of consecutive True per row."""
    best = np.zeros(mask.shape[0])
    cur = np.zeros(mask.shape[0])
    for j in range(mask.shape[1]):
        cur = np.where(mask[:, j], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def window(a: np.ndarray, last: int | None) -> np.ndarray:
    return a if last is None else a[:, -min(last, a.shape[1]):]


# ================================================================ robot-specific signals
def gripper_gap(P: Prefix) -> np.ndarray:
    """Can: finger gap in metres. Real arm: gripper joint reading, oriented so that larger = more open."""
    if P.dataset == "robomimic":
        return P.ch("gripper_qpos0") - P.ch("gripper_qpos1")
    return REAL_GRIPPER_SIGN * P.ch(f"joint_pos{REAL_GRIPPER}")


def closure_step(P: Prefix, level: float) -> np.ndarray:
    """First step at which the gripper is closed: it has opened, then its gap dropped below `level`.

    Can: `level` is a gap in metres. Real arm: `level` is a share of this attempt's own opening so far
    (closed = the gap has dropped back by that share of the largest opening seen), because grippers on
    different tasks open by different amounts.
    """
    g = gripper_gap(P)
    if P.dataset == "robomimic":
        opened = np.maximum.accumulate(g, 1) > CAN_OPEN_WIDTH
        return first_true(opened & (g < level))
    # Some tasks start half open (about 9) and briefly close before opening fully (about 15-38); others start
    # fully open (about 31). A grasp is a drop of `level` x the largest opening so far, once that opening has
    # reached REAL_MIN_OPENING, so the early brief close from the half-open start does not count.
    peak = np.maximum.accumulate(g, 1)
    return first_true((peak >= REAL_MIN_OPENING) & (g < (1 - level) * peak))


def height_signal(P: Prefix) -> np.ndarray:
    """Can: end-effector height (m). Real arm: shoulder-lift joint, the joint that raises the arm (degrees).

    Its direction on the real arm is not assumed: rules using it choose the direction on training folds.
    """
    if P.dataset == "robomimic":
        return P.ch("eef_pos2")
    return P.ch(f"joint_pos{REAL_LIFT_JOINT}")


def arm_speed(P: Prefix) -> np.ndarray:
    """Can: end-effector speed (m/s). Real arm: joint-space speed of the five arm joints (deg/s). n x (steps-1)."""
    if P.dataset == "robomimic":
        p = P.chs("eef_pos", range(3))
    else:
        p = P.chs("joint_pos", REAL_ARM_JOINTS)
    return np.linalg.norm(np.diff(p, axis=1), axis=2) * P.hz


def commands(P: Prefix, part: str) -> np.ndarray:
    """Commands sent to the arm (Can: policy actions; real arm: joint commands). n x steps x k."""
    if P.dataset == "robomimic":
        idx = range(6) if part == "arm" else [6]
        return P.chs("action", idx)
    idx = REAL_ARM_JOINTS if part == "arm" else [REAL_GRIPPER]
    return P.chs("joint_cmd", idx)


# Real arm (SO-101, LeRobot order): shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
REAL_ARM_JOINTS = [0, 1, 2, 3, 4]
REAL_GRIPPER = 5
REAL_LIFT_JOINT = 1
REAL_GRIPPER_SIGN = 1.0      # SO-101 gripper.pos: about 1 = closed, about 31 = open (checked on the data)
REAL_MIN_OPENING = 12.0      # gripper units: a full opening (the half-open start is about 9)


# ================================================================ rule classes
class Rule:
    id = ""
    name = ""
    tiers = {}                 # dataset -> tiers it runs on
    grid = [{}]

    def grid_for(self, dataset: str) -> list:
        """Settings tried on the training folds (the first one wins ties: the grids go from simple to complex)."""
        return self.grid

    def applies(self, dataset: str, tier: str) -> bool:
        return tier in self.tiers.get(dataset, ())

    def fit(self, P: Prefix, tr: np.ndarray, y: np.ndarray, params: dict, per_task: bool):
        raise NotImplementedError

    def score(self, state, P: Prefix, rows: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def describe(self, state) -> dict:
        return {}


class SignalRule(Rule):
    """A fixed per-attempt signal; only the direction is learned (on training rows, by the sign of the AUC)."""
    learn_direction = True

    def signal(self, P: Prefix, params: dict) -> np.ndarray:
        raise NotImplementedError

    def cached(self, P: Prefix, params: dict) -> np.ndarray:
        key = (self.id, tuple(sorted(params.items())))
        if key not in P.cache:
            s = np.asarray(self.signal(P, params), float)
            if not np.isfinite(s).all():
                raise ValueError(f"{self.id}: non-finite signal")
            P.cache[key] = s
        return P.cache[key]

    def fit(self, P, tr, y, params, per_task):
        s = self.cached(P, params)
        sign = 1.0
        if self.learn_direction and auc(s[tr], y) < 0.5:
            sign = -1.0
        return {"params": params, "sign": sign}

    def score(self, state, P, rows):
        return state["sign"] * self.cached(P, state["params"])[rows]

    def describe(self, state):
        return {"params": state["params"], "direction": "as defined" if state["sign"] > 0 else "reversed"}


ALL = {"robomimic": ("cheap", "full"), "armnetbench": ("cheap",)}
CHEAP_BOTH = {"robomimic": ("cheap", "full"), "armnetbench": ("cheap",)}
FULL_ONLY = {"robomimic": ("full",)}


class R0Timeout(SignalRule):
    id, name = "R0", "Fixed timeout: alarm if the task is not done by the usual time"
    tiers = ALL
    learn_direction = False

    def signal(self, P, params):
        # Attempts that already finished are dropped at each prediction time (analysis plan), so every attempt
        # still running is "not done yet": the timeout cannot tell them apart before the usual finishing time.
        return np.ones(len(P.ids))


class R1Shut(SignalRule):
    id, name = "R1", "Gripper closed almost fully shut: nothing between the fingers"
    tiers = CHEAP_BOTH
    grid = [{"stat": "last"}, {"stat": "min_last_0.5s"}]

    def signal(self, P, params):
        g = gripper_gap(P)
        g = g[:, -1] if params["stat"] == "last" else window(g, P.hz // 2).min(1)
        return -g                                    # smaller gap = more shut = higher score


class R2NotClosed(SignalRule):
    id, name = "R2", "Gripper not closed by the usual time"
    tiers = CHEAP_BOTH

    def grid_for(self, dataset):
        levels = (0.055, 0.06, 0.065, 0.07) if dataset == "robomimic" else (0.3, 0.5, 0.7)
        return [{"level": v} for v in levels]

    def signal(self, P, params):
        tc = closure_step(P, params["level"])
        # Closed: score = -(seconds since closing), so a threshold at -k means "not closed by T - k" and the
        # threshold set at a fixed false-alarm rate is the usual closing time. Not closed yet: score > 0, and a
        # wider-open gripper scores higher (further from closing), so the many not-yet-closed attempts are not
        # one tied block that no threshold can split.
        g = gripper_gap(P)[:, -1] / (CAN_GAP_SCALE if P.dataset == "robomimic" else REAL_GAP_SCALE)
        return np.where(tc < 0, 1.0 + np.clip(g, 0.0, 1.0), -(P.steps - tc) / P.hz)


class R3NotRising(SignalRule):
    id, name = "R3", "End-effector not rising after the gripper closed"
    tiers = CHEAP_BOTH

    def grid_for(self, dataset):
        levels = (0.06, 0.065, 0.07) if dataset == "robomimic" else (0.3, 0.5, 0.7)
        return [{"level": v, "stat": s} for v in levels for s in ("max", "last")]

    def signal(self, P, params):
        tc = closure_step(P, params["level"])
        h = height_signal(P)
        gain = np.zeros(len(P.ids))
        for i in np.flatnonzero(tc >= 0):
            seg = h[i, tc[i]:] - h[i, tc[i]]
            gain[i] = seg.max() if params["stat"] == "max" else seg[-1]
        return -gain                                  # not closed, or closed but not risen = 0 gain


class R4Stalled(SignalRule):
    id, name = "R4", "Arm stalled: speed near zero for many steps before grasping"
    tiers = CHEAP_BOTH

    def grid_for(self, dataset):
        v = (0.03, 0.06, 0.1, 0.15) if dataset == "robomimic" else (2.0, 5.0, 10.0, 20.0)
        return [{"speed": s} for s in v]

    def signal(self, P, params):
        sp = arm_speed(P)
        level = CAN_CLOSE_LEVEL if P.dataset == "robomimic" else 0.5
        tc = closure_step(P, level)
        before = np.ones_like(sp, bool)
        for i in np.flatnonzero(tc >= 0):
            before[i, max(tc[i] - 1, 0):] = False     # only the approach, before the grasp
        return longest_run((sp < params["speed"]) & before) / P.hz   # seconds of stall


class R10Tracking(SignalRule):
    id, name = "R10", "Tracking error: joints lag far behind their commands"
    tiers = {"armnetbench": ("cheap",)}
    grid = [{"joints": j, "last": w} for j in ("arm", "gripper", "all") for w in (None, 20)]

    def signal(self, P, params):
        idx = {"arm": REAL_ARM_JOINTS, "gripper": [REAL_GRIPPER], "all": REAL_ARM_JOINTS + [REAL_GRIPPER]}
        e = np.abs(P.chs("track_err", idx[params["joints"]]))
        return window(e.mean(2), params["last"]).mean(1)


class R11Jitter(SignalRule):
    id, name = "R11", "Command jitter: the commands change direction often (a hesitating policy)"
    tiers = CHEAP_BOTH
    grid = [{"part": p, "order": o, "last": w} for p in ("arm", "gripper") for o in (1, 2) for w in (None, 20)]

    def signal(self, P, params):
        c = commands(P, params["part"])
        d = np.abs(np.diff(c, n=params["order"], axis=1)).mean(2)
        return window(d, params["last"]).mean(1)


class R5Far(SignalRule):
    id, name = "R5", "Gripper still far from the object"
    tiers = FULL_ONLY
    learn_direction = False
    grid = [{"stat": "last"}, {"stat": "min"}, {"stat": "mean_last_0.5s"}]

    def signal(self, P, params):
        d = P.ch("can_to_eef_dist")
        return {"last": d[:, -1], "min": d.min(1), "mean_last_0.5s": window(d, P.hz // 2).mean(1)}[params["stat"]]


# ---------------------------------------------------------------- rules that compare with training successes
class R6NotLifted(Rule):
    id, name = "R6", "Object not lifted, or gripper still open"
    tiers = FULL_ONLY
    grid = [{"mode": "lift"}, {"mode": "open"}, {"mode": "either"}]

    @staticmethod
    def parts(P):
        if "R6parts" not in P.cache:
            cz = P.ch("can_pos2")
            P.cache["R6parts"] = {"not_lifted": -(cz.max(1) - cz[:, 0]), "open": gripper_gap(P)[:, -1]}
        return P.cache["R6parts"]

    def fit(self, P, tr, y, params, per_task):
        parts = self.parts(P)
        use = ["not_lifted", "open"] if params["mode"] == "either" else \
              ["not_lifted"] if params["mode"] == "lift" else ["open"]
        ok = tr[y == 0]
        return {"params": params, "ref": {k: parts[k][ok] for k in use}}

    def score(self, state, P, rows):
        parts = self.parts(P)
        return np.max([success_cdf(r, parts[k][rows]) for k, r in state["ref"].items()], axis=0)

    def describe(self, state):
        return {"params": state["params"]}


def milestone_steps(P: Prefix) -> dict:
    """Step at which each progress milestone was first reached; steps (= not yet) if it was not reached."""
    if "milestones" not in P.cache:
        m = {"closed": closure_step(P, CAN_CLOSE_LEVEL)}
        if P.tier == "full":
            m["at_can"] = first_true(P.ch("can_to_eef_dist") < CAN_NEAR)
            cz = P.ch("can_pos2")
            m["lifted"] = first_true(cz - cz[:, :1] > CAN_LIFT)
        else:
            h = P.ch("eef_pos2")
            m["arm_lowered"] = first_true(h - h[:, :1] < -0.05)
        P.cache["milestones"] = {k: np.where(v < 0, P.steps, v).astype(float) for k, v in m.items()}
    return P.cache["milestones"]


class R7Schedule(Rule):
    id, name = "R7", "Task-progress schedule compared with typical successes"
    tiers = {"robomimic": ("full",)}
    grid = [{"combine": "mean"}, {"combine": "max"}]

    def fit(self, P, tr, y, params, per_task):
        ms = milestone_steps(P)
        return {"params": params, "ref": {k: v[tr[y == 0]] for k, v in ms.items()}}

    def score(self, state, P, rows):
        ms = milestone_steps(P)
        late = [success_cdf(state["ref"][k], ms[k][rows]) for k in state["ref"]]
        return np.mean(late, 0) if state["params"]["combine"] == "mean" else np.max(late, 0)

    def describe(self, state):
        return {"params": state["params"]}


def _rule_detection(s: np.ndarray, y: np.ndarray, fa: float) -> float:
    """In-sample detection at false-alarm rate fa (used only to rank R8's candidate members)."""
    thr = threshold_at(s[y == 0], fa)
    return float((s[y == 1] > thr).mean()) if (y == 1).any() else 0.0


class R8AnyOf(Rule):
    id, name = "R8", "Any-of vote of the best cheap rules: what an integrator deploys today"
    tiers = CHEAP_BOTH
    grid = [{"k": 2}, {"k": 3}]
    fa = 0.10                       # set by the runner to the dataset's primary false-alarm rate

    def candidates(self, dataset):
        ids = ["R1", "R2", "R3", "R4", "R11"] + (["R10"] if dataset == "armnetbench" else [])
        return [RULES[i] for i in ids]

    def fit(self, P, tr, y, params, per_task):
        ranked = []
        for r in self.candidates(P.dataset):
            best = None
            for p in r.grid_for(P.dataset):
                st = r.fit(P, tr, y, p, per_task)
                d = _rule_detection(r.score(st, P, tr), y, self.fa)
                if best is None or d > best[0]:
                    best = (d, st)
            ranked.append((best[0], r, best[1]))
        ranked.sort(key=lambda x: -x[0])
        chosen = ranked[:params["k"]]
        ok = tr[y == 0]
        return {"params": params, "members": [(r, st, r.score(st, P, ok)) for _, r, st in chosen]}

    def score(self, state, P, rows):
        # Each member is put on one scale (how unusual the attempt is for a training success), and the vote
        # alarms when any member is unusual enough: the maximum. On the real arm the per-task thresholds are
        # applied to this combined score (comparing with same-task successes only was tried and was weaker:
        # 10 to 60 successes per task make the scale too coarse).
        return np.max([success_cdf(ref, r.score(st, P, rows)) for r, st, ref in state["members"]], axis=0)

    def describe(self, state):
        return {"params": state["params"], "members": [{r.id: r.describe(st)} for r, st, _ in state["members"]]}


class R9Escalation(Rule):
    id, name = "R9", "Rule-based escalation: cheap rules decide, object state requested only in a fixed ambiguous state"
    tiers = FULL_ONLY
    grid = [{"k": 2}, {"k": 3}]

    @staticmethod
    def ambiguous(P):
        """Fixed state: the gripper has closed but is not fully shut. Cheap sensors cannot tell whether the can is
        between the fingers or the fingers stopped on something else, so the object state is requested."""
        tc = closure_step(P, CAN_CLOSE_LEVEL)
        return (tc >= 0) & (gripper_gap(P)[:, -1] > CAN_SHUT_WIDTH)

    def fit(self, P, tr, y, params, per_task):
        cheap = RULES["R8"].fit(P, tr, y, params, per_task)
        obj = RULES["R6"].fit(P, tr, y, {"mode": "lift"}, per_task)
        far = RULES["R5"].fit(P, tr, y, {"stat": "last"}, per_task)
        far_ref = RULES["R5"].score(far, P, tr)[y == 0]
        return {"params": params, "cheap": cheap, "obj": obj, "far": far, "far_ref": far_ref}

    def score(self, state, P, rows):
        c = RULES["R8"].score(state["cheap"], P, rows)
        o = np.maximum(RULES["R6"].score(state["obj"], P, rows),
                       success_cdf(state["far_ref"], RULES["R5"].score(state["far"], P, rows)))
        return np.where(self.ambiguous(P)[rows], o, c)

    def describe(self, state):
        return {"params": state["params"], "cheap": RULES["R8"].describe(state["cheap"])}


class S1Nearest(Rule):
    id, name = "S1", "Distance (dynamic time warping) to the nearest successful training attempt"
    tiers = ALL

    def fit(self, P, tr, y, params, per_task):
        return {"refs": tr[y == 0], "per_task": per_task}

    def score(self, state, P, rows):
        if P.dtw is None:
            raise ValueError("S1 needs P.dtw (scripts/task03_rules.py computes it)")
        refs = state["refs"]
        out = np.empty(len(rows))
        for j, i in enumerate(rows):
            r = refs[refs != i]
            if state["per_task"]:
                same = r[P.task[r] == P.task[i]]
                r = same if len(same) else r
            out[j] = P.dtw[i, r].min()
        return out

    def describe(self, state):
        return {"references": int(len(state["refs"])), "per_task_references": state["per_task"]}


class T1Tree(Rule):
    id, name = "T1", "Decision tree of depth 2-3 on the shared summary features: a learned rule"
    tiers = ALL
    grid = [{"depth": d, "leaf": m} for d in (2, 3) for m in (10, 30)]

    def fit(self, P, tr, y, params, per_task):
        from sklearn.tree import DecisionTreeClassifier

        tree = DecisionTreeClassifier(max_depth=params["depth"], min_samples_leaf=params["leaf"],
                                      class_weight="balanced", random_state=490)
        Z = P.summaries.to_numpy()
        tree.fit(Z[tr], y)
        ref = tree.predict_proba(Z[tr[y == 0]])[:, 1]
        return {"params": params, "tree": tree, "features": list(P.summaries.columns), "ref": ref}

    def score(self, state, P, rows):
        # A tree has a few leaves, and each refit has slightly different leaf values, so a threshold set on one
        # fit's scores can fall between another fit's leaves. Scoring by the share of the tree's own training
        # successes below the leaf value puts every fit on the same scale, so validation thresholds carry over.
        return success_cdf(state["ref"], state["tree"].predict_proba(P.summaries.to_numpy()[rows])[:, 1])

    def describe(self, state):
        from sklearn.tree import export_text

        return {"params": state["params"], "tree": export_text(state["tree"], feature_names=state["features"])}


# ---------------------------------------------------------------- registry
RULES = {r.id: r for r in [R0Timeout(), R1Shut(), R2NotClosed(), R3NotRising(), R4Stalled(), R5Far(),
                           R6NotLifted(), R7Schedule(), R8AnyOf(), R9Escalation(), R10Tracking(), R11Jitter(),
                           S1Nearest(), T1Tree()]}


# ================================================================ S1 distances
def dtw_matrix(X: np.ndarray, cols: np.ndarray, band: float = 0.2, chunk: int = 20_000) -> np.ndarray:
    """DTW distance from every attempt to every attempt in `cols` (n x n, NaN outside `cols`).

    X is n x T x C, already downsampled and in shared physical units. Local cost = Euclidean distance between
    frames; Sakoe-Chiba band of `band` x T; result divided by T so different prediction times are comparable.
    """
    n, T, _ = X.shape
    w = max(1, int(round(band * T)))
    out = np.full((n, n), np.nan)
    ii, jj = np.meshgrid(np.arange(n), np.asarray(cols), indexing="ij")
    pairs = np.stack([ii.ravel(), jj.ravel()], axis=1)
    for s in range(0, len(pairs), chunk):
        p = pairs[s:s + chunk]
        A, B = X[p[:, 0]], X[p[:, 1]]
        prev = np.full((len(p), T + 1), np.inf)
        prev[:, 0] = 0.0
        for a in range(1, T + 1):
            cur = np.full((len(p), T + 1), np.inf)
            lo, hi = max(1, a - w), min(T, a + w)
            cost = np.linalg.norm(A[:, a - 1:a, :] - B[:, lo - 1:hi, :], axis=2)
            for b in range(lo, hi + 1):
                cur[:, b] = cost[:, b - lo] + np.minimum(np.minimum(prev[:, b], prev[:, b - 1]), cur[:, b - 1])
            prev = cur
        out[p[:, 0], p[:, 1]] = prev[:, T] / T
    return out
