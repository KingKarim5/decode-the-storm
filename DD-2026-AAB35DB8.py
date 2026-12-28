"""Decode the Storm controller.

Three layers, rebuilt every tick from the observed state:

1. Forecast  - an exact copy of the engine's physics rolled forward: wind, drifting and surging storms, no-fly zones.
2. Planner   - every drone owns a short list of trips (hub, charge, load, drops). New orders are inserted where they add
               the most discounted points, then a small destroy-and-repair search keeps improving the whole fleet plan.
               A live price on drone time makes the fleet picky when busy and willing when drones are idle.
3. Pilot     - turns plans into actions. A move is only sent if the drone still has a simulated, no-fly-free route to a
               hub afterwards ("return certificate"), so drones do not gamble with their battery.
"""
from __future__ import annotations

import math
import random
from itertools import permutations

from skyfleet.helpers import DRONE_SPECS

hypot = math.hypot
sqrt = math.sqrt
ceil = math.ceil
INF = float("inf")
CLASSES = ("SCOUT", "RUNNER", "HEAVY")
SPD = tuple(float(DRONE_SPECS[c]["max_speed"]) for c in CLASSES)
CAP = tuple(float(DRONE_SPECS[c]["max_payload"]) for c in CLASSES)
BAT = tuple(float(DRONE_SPECS[c]["max_battery"]) for c in CLASSES)
BASE = tuple(float(DRONE_SPECS[c]["base_drain"]) for c in CLASSES)
SENS = tuple(float(DRONE_SPECS[c]["sensor_radius"]) for c in CLASSES)
PRIO = {"STANDARD": 1.0, "URGENT": 2.0, "CRITICAL": 4.0}

DOCK = 24.9        # hub radius is 25; observations are rounded, so stay just inside
DROP = 19.9        # delivery radius is 20
H = 64             # forecast horizon in ticks
FAR = (99, INF, INF)

# ---- tunables -------------------------------------------------------------------------------------------------
TOTAL = 54000.0         # typical total order value of a map; refined live from the orders seen so far
GAMMA = 0.975           # value kept per tick of delay
LE = 0.0125             # score points per unit of battery: the slope of 175 * E / (E + 32) at a typical map's end
MU = 0.12               # price of a drone's time in score points per tick, when the whole fleet is busy
MUL = 0.2               # lowest share of that price, when many drones are idle
SL = 0.3                # idle share of the fleet at which the price bottoms out
RC = 0.4                # share of recharge time that really blocks a drone
MARG = 2.5              # planning battery margin
ITERS = 6               # destroy-and-repair rounds per tick
EVALS = 3000            # hard cap on plan evaluations per tick (the sandbox has no clock)
BUDGET = 350000         # plan evaluations per match before the search is switched off, to stay far below the CPU limit
WORK = 900000           # simulated flight ticks per match before planning slims down (only extreme storm maps get there)
POOL = 28               # unassigned orders considered per tick
MAXTRIPS = 3
MAXB = 5
RECON = 2.5             # points expected per hidden order
SCOUTS = 4
GROW = 0.42             # predicted surge of a calm storm, as a share of its base radius
OFFS = 8.0              # average head start gained by stopping on the near side of the previous stop


class Order:
    __slots__ = ("id", "x", "y", "hk", "w", "val", "early", "dead", "exp", "spawn", "decay", "fl", "avail", "pot")


class Drone:
    __slots__ = ("id", "i", "ci", "x", "y", "b", "w", "cargo", "hub", "cap", "maxb", "status")


def seg_dist(ax, ay, bx, by, cx, cy):
    dx, dy = bx - ax, by - ay
    q = dx * dx + dy * dy
    if q < 1e-12:
        return hypot(cx - ax, cy - ay)
    u = ((cx - ax) * dx + (cy - ay) * dy) / q
    u = 0.0 if u < 0.0 else 1.0 if u > 1.0 else u
    return hypot(cx - ax - u * dx, cy - ay - u * dy)


class SkyFleetController:
    # ------------------------------------------------------------------------------------------------ set-up
    def __init__(self, config: dict) -> None:
        self.hubs = config["hubs"]
        self.hk = {h["id"]: -1 - i for i, h in enumerate(self.hubs)}
        self.hid = {v: k for k, v in self.hk.items()}
        self.hpos = [(float(h["x"]), float(h["y"]), -1 - i) for i, h in enumerate(self.hubs)]
        self.pads = {-1 - i: int(h["charge_pads"]) for i, h in enumerate(self.hubs)}
        self.loc = {k: (x, y) for x, y, k in self.hpos}
        self.last = int(config["max_ticks"]) - 1
        self.rng = random.Random(20261228)
        self.disc = [GAMMA ** k for k in range(400)]
        self.plans: dict = {}
        self.surge: dict = {}
        self.lm: dict = {}
        self.rm: dict = {}
        self.sig = None
        self.zkey: dict = {}
        self.fallbacks = 0
        self.last_error = ""
        self.seen: set = set()
        self.total = 0.0        # order value seen so far
        self.idle = 0.0         # smoothed number of idle drones
        self.spent = 0          # plan evaluations used so far
        self.work = 0           # flight ticks simulated so far, the other big user of CPU time

    def select_fleet(self, config: dict) -> list[dict] | None:
        """Scouts first, then as many Runners as the budget allows. Never exceeds budget or fleet size."""
        spec = config["drone_specs"]
        budget, size = int(config["fleet_budget"]), int(config["max_fleet_size"])
        cs, cr = int(spec["SCOUT"]["cost"]), int(spec["RUNNER"]["cost"])
        s = min(SCOUTS, budget // cs, size)
        r = min((budget - s * cs) // cr, size - s)
        if budget - s * cs - r * cr >= cs and s + r < size:
            s += 1
        if s + r < 1:
            return None
        ids = [h["id"] for h in config["hubs"]]
        out = []
        for i in range(r):
            out.append({"drone_class": "RUNNER", "home_hub": ids[i % len(ids)]})
        for i in range(s):
            out.append({"drone_class": "SCOUT", "home_hub": ids[(r + i) % len(ids)]})
        return out

    # ------------------------------------------------------------------------------------------------ entry point
    def decide(self, state: dict) -> list[dict]:
        try:
            return self._decide(state)
        except Exception as exc:  # a crash would zero the map, so degrade to a safe return-to-hub policy
            self.fallbacks += 1
            self.last_error = repr(exc)
            try:
                return self._safe(state)
            except Exception:
                return []

    def _safe(self, state):
        out = []
        for d in state["drones"]:
            if d["crashed"]:
                continue
            h = min(state["hubs"], key=lambda q: (hypot(d["x"] - q["x"], d["y"] - q["y"]), q["id"]))
            if hypot(d["x"] - h["x"], d["y"] - h["y"]) <= DOCK:
                out.append({"type": "CHARGE", "drone_id": d["id"], "hub_id": h["id"]})
            else:
                out.append({"type": "MOVE", "drone_id": d["id"], "x": h["x"], "y": h["y"]})
        return out

    # ------------------------------------------------------------------------------------------------ forecast
    def _forecast(self, s):
        t = self.t
        sched = [(f["tick"], f["vx"], f["vy"]) for f in s["wind_forecast"]]
        vx, vy = s["wind"]["vx"], s["wind"]["vy"]
        W, j = [], 0
        for k in range(H + 1):
            while j < len(sched) and sched[j][0] <= t + k:
                vx, vy = sched[j][1], sched[j][2]
                j += 1
            W.append((0.35 * vx, 0.35 * vy))
        self.W = W
        tracks = []
        stat = []
        for st in s["storms"]:
            tracks.append(self._storm_track(st, t))
            stat.append((st["id"], st["surge_status"], self.surge[st["id"]].get("end")))
        self.S = [tuple(tr[k] for tr in tracks) for k in range(H + 1)]
        # Surges are announced only 10 ticks ahead. Predict that any calm storm may grow as soon as that allows, and
        # let the return certificate use this gloomier forecast, so a late surge cannot cut a drone off from its hub.
        up = [GROW * st["base_radius"] if st["surge_status"] == "CALM" else 0.0 for st in s["storms"]]
        self.SR = [tuple((q[0], q[1], q[2] + g * min(1.0, max(0.0, (k - 10) / 5.0))) for q, g in zip(self.S[k], up)) for k in range(H + 1)]
        self.Z = [(z["x"], z["y"], z["radius"] + 0.01, z["start_tick"] - t, z["end_tick"] - t) for z in s["no_fly_zones"]]
        self.N = [tuple((x, y, r) for x, y, r, a, b in self.Z if a <= k <= b) for k in range(H + 1)]
        sig = (tuple(stat), tuple(z["id"] for z in s["no_fly_zones"]), len(sched), sched[-1][0] if sched else -1)
        if sig != self.sig:
            self.sig = sig
            self.lm.clear()
            self.rm.clear()

    def _storm_track(self, st, t):
        """Positions follow the engine exactly. The surge end is never published, so it is inferred once shrinking starts."""
        m = self.surge.setdefault(st["id"], {})
        base, tgt, r, status = st["base_radius"], st["target_radius"], st["radius"], st["surge_status"]
        if status == "CALM":
            m.clear()
        elif status == "WARNING":
            m.setdefault("start", t + 10)
        else:
            m.setdefault("start", t)
            if m.get("prev", 0.0) > r + 0.02 and "end" not in m and tgt > base:
                m["end"] = t + int(round(5.0 * (r - base) / (tgt - base)))
        m["prev"] = r
        x, y, vx, vy = st["x"], st["y"], st["vx"], st["vy"]
        out = []
        for k in range(H + 1):
            if k:
                wx, wy = self.W[k]
                x += vx + wx * 0.428571428571
                y += vy + wy * 0.428571428571
                if x < 0.0:
                    x, vx = -x, abs(vx)
                elif x > 1000.0:
                    x, vx = 2000.0 - x, -abs(vx)
                if y < 0.0:
                    y, vy = -y, abs(vy)
                elif y > 1000.0:
                    y, vy = 2000.0 - y, -abs(vy)
                if status == "CALM":
                    r = base
                else:
                    up = min(1.0, max(0.0, (t + k - m["start"]) / 5.0))
                    if "end" in m:
                        up = min(up, max(0.0, (m["end"] - t - k) / 5.0))
                    r = base + (tgt - base) * up
            out.append((x, y, r + 0.02))
        return out

    # ------------------------------------------------------------------------------------------------ flight model
    def _speed(self, x, y, ci, k):
        v = SPD[ci]
        for cx, cy, r in self.S[k]:
            if hypot(x - cx, y - cy) <= r:
                v *= 0.55
                break
        for cx, cy, r in self.N[k]:
            if hypot(x - cx, y - cy) <= r:
                v *= 0.5
                break
        return v

    def _cmd(self, px, py, qx, qy, rad, v, k, avoid):
        """Commanded MOVE target for one tick towards (qx, qy), wind-compensated, going around blocking circles."""
        dx, dy = qx - px, qy - py
        D = hypot(dx, dy)
        wx, wy = self.W[k]
        if D < 1e-6:
            return px, py
        ux, uy = dx / D, dy / D
        need = max(0.05, D - rad + 0.02)
        block, ba = None, INF
        dot = ux * wx + uy * wy
        gs = max(3.0, dot + sqrt(max(0.0, v * v - (wx * wx + wy * wy - dot * dot))))    # ground speed on the straight line
        for z in self.Z:
            cx, cy, r, st, en = z
            ex, ey = cx - px, cy - py
            al = ex * ux + ey * uy
            d2 = ex * ex + ey * ey
            R = r + 2.0
            p2 = d2 - al * al
            if p2 >= R * R:
                continue
            h = sqrt(R * R - p2)
            a, b = al - h, al + h
            if b <= 0.0 or a >= need:
                continue
            if k + ceil(min(b, need) / gs + 0.1) - 1 < st or k + int(max(a, 0.0) / gs) > en:
                continue
            if a < ba:
                ba, block = a, (cx, cy, R, r, d2, b, True)
        if avoid:
            now = self.S[k]
            for i in range(len(now)):
                cx, cy, r = now[i]
                kc = min(H, k + int(min(25.0, max(0.0, hypot(cx - px, cy - py) - r) / v)))
                cx, cy, r = self.S[kc][i]
                R = r + 3.0
                if hypot(cx - qx, cy - qy) <= R:
                    continue
                ex, ey = cx - px, cy - py
                d2 = ex * ex + ey * ey
                if d2 <= r * r:
                    continue
                al = ex * ux + ey * uy
                if d2 <= R * R:                              # on the safety line itself: keep circling, do not cut in
                    if al <= 0.0:
                        continue
                    R = sqrt(d2) * 0.99999
                p2 = d2 - al * al
                if p2 >= R * R:
                    continue
                h = sqrt(R * R - p2)
                a = al - h
                if al + h <= 0.0 or a >= need:
                    continue
                if a < ba:
                    ba, block = a, (cx, cy, R, r, d2, al + h, False)
        hx, hy, lim = ux, uy, need
        if block is not None:
            cx, cy, R, r, d2, b, hard = block
            d = sqrt(d2)
            ex, ey = cx - px, cy - py
            if d <= r:                       # inside the circle: leave by whichever way is quicker
                if d > 1e-6 and ceil((r + 1.0 - d) / v) < ceil(min(b, need) / v):
                    hx, hy, lim = -ex / d, -ey / d, INF
            else:
                if d < R:
                    R = d * 0.99999
                al = math.asin(R / d)
                th = math.atan2(ey, ex)
                T = sqrt(max(0.0, d2 - R * R))
                dq = max(R, hypot(qx - cx, qy - cy))
                bet = math.acos(R / d) + math.acos(R / dq)
                ccw = (math.atan2(qy - cy, qx - cx) - math.atan2(py - cy, px - cx)) % (2 * math.pi)
                best = INF
                for ang, arc in ((th - al, ccw - bet), (th + al, 2 * math.pi - ccw - bet)):
                    c, s = math.cos(ang), math.sin(ang)
                    cost = R * max(0.0, arc)
                    ex2, ey2 = px + c * T, py + s * T
                    if not (4.0 <= ex2 <= 996.0 and 4.0 <= ey2 <= 996.0):
                        cost += 500.0
                    for z in self.Z:
                        if (z[0] != cx or z[1] != cy) and z[3] <= k + T / v + 2 and z[4] >= k and seg_dist(px, py, ex2, ey2, z[0], z[1]) < z[2]:
                            cost += 400.0
                    if cost < best - 1e-9:
                        best, hx, hy = cost, c, s
                lim = INF
        dot = hx * wx + hy * wy
        q = v * v - (wx * wx + wy * wy - dot * dot)
        g = dot + sqrt(q) if q > 0.0 else 0.0
        if g <= 0.5:
            tx, ty = px + hx * v, py + hy * v
        else:
            if lim < g:
                g = lim
            tx, ty = px + hx * g - wx, py + hy * g - wy
        return min(1000.0, max(0.0, tx)), min(1000.0, max(0.0, ty))

    def _step(self, px, py, tx, ty, v, k):
        """One engine tick of MOVE. Returns new position, storm multiplier, distance flown, no-fly hit."""
        dx, dy = tx - px, ty - py
        wx, wy = self.W[k]
        D = hypot(dx, dy)
        if D > 1e-6:
            f = (v if v < D else D) / D
            nx, ny = px + dx * f + wx, py + dy * f + wy
        else:
            nx, ny = px + wx, py + wy
        nx = min(1000.0, max(0.0, nx))
        ny = min(1000.0, max(0.0, ny))
        m = 1.0
        for cx, cy, r in self.S[k]:
            if seg_dist(px, py, nx, ny, cx, cy) <= r:
                m = 2.4
                break
        hit = 0
        for cx, cy, r in self.N[k]:
            if seg_dist(px, py, nx, ny, cx, cy) <= r:
                hit = 1
                break
        return nx, ny, m, hypot(nx - px, ny - py), hit

    def fly(self, px, py, qx, qy, rad, ci, k, avoid):
        """Simulate a whole leg. Returns ticks, drain-weighted ticks, drain-weighted distance, no-fly hits."""
        n, ne, le, hits = 0, 0.0, 0.0, 0
        while hypot(qx - px, qy - py) > rad:
            if n >= 58:
                self.work += n
                return 99, INF, INF, 9
            kk = k if k < H else H
            v = self._speed(px, py, ci, kk)
            tx, ty = self._cmd(px, py, qx, qy, rad, v, kk, avoid)
            px, py, m, dist, hit = self._step(px, py, tx, ty, v, kk)
            n += 1
            k += 1
            ne += m
            le += m * dist
            hits += hit
        self.work += n
        return n, ne, le, hits

    def _target(self, key, ci, karr):
        """Aim point and radius for a location, or None when a no-fly zone makes it unreachable at that time."""
        x, y = self.loc[key]
        if type(key) is int:
            return (x, y, DOCK) if key < 0 else (x, y, SENS[ci] - 1.0)
        for cx, cy, r, st, en in self.Z:
            d = hypot(x - cx, y - cy)
            if d > r + 2.0 or karr > en:
                continue
            if karr + 2 + ceil((r + 1.0 - d) / SPD[ci]) < st:
                continue
            gap = r + 2.5 - d
            if gap > 19.0 or d < 1.0:
                return None
            f = (r + 2.5) / d
            return cx + (x - cx) * f, cy + (y - cy) * f, 0.8
        return x, y, DROP

    def leg(self, a, b, ci, t):
        """Cached travel estimate from location a to location b, leaving at tick t: (ticks, drain ticks, drain distance)."""
        key = (a, b, ci, t // 3)
        memo = self.dm if type(a) is int and 0 <= a < 1000 else self.lm
        r = memo.get(key)
        if r is None:
            ax, ay = self.loc[a]
            if type(a) is not int or a < 0:
                bx, by = self.loc[b]
                D = hypot(bx - ax, by - ay)
                if D > 60.0:
                    ax += (bx - ax) * OFFS / D
                    ay += (by - ay) * OFFS / D
            r = memo[key] = self._leg(ax, ay, b, ci, min(H, max(0, t - self.t)))
        return r

    def _leg(self, ax, ay, b, ci, k):
        bx, by = self.loc[b]
        D = hypot(bx - ax, by - ay)
        tg = self._target(b, ci, k + int(D / SPD[ci]))
        if tg is None:
            return FAR
        bx, by, rad = tg
        D = hypot(bx - ax, by - ay)
        L = D - rad
        if L <= 0.0:
            return 0, 0.0, 0.0
        ux, uy = (bx - ax) / D, (by - ay) / D
        v = SPD[ci]
        n, left, kk = 0, L, k
        while left > 1e-9:
            wx, wy = self.W[kk]
            dot = ux * wx + uy * wy
            g = max(3.0, dot + sqrt(max(0.0, v * v - (wx * wx + wy * wy - dot * dot))))
            left -= g
            n += 1
            kk = kk + 1 if kk < H else H
        storm = zone = False
        for cx, cy, r, st, en in self.Z:
            if k <= en and k + n + 2 >= st and seg_dist(ax, ay, bx, by, cx, cy) < r + 3.0:
                zone = True
                break
        for q in (k, min(H, k + n // 2), min(H, k + n)):
            for cx, cy, r in self.S[q]:
                if seg_dist(ax, ay, bx, by, cx, cy) < r + 5.0:
                    storm = True
        if not storm and not zone:
            return n, float(n), L
        best, bc = FAR, INF
        for av in ((False, True) if storm and self.work < WORK else (False,)):
            m, ne, le, hits = self.fly(ax, ay, bx, by, rad, ci, k, av)
            if m >= 99 or hits:
                continue
            c = m + (ne * BASE[ci] + 0.035 * le) * 0.12
            if c < bc:
                bc, best = c, (m, ne, le)
        return best

    def res(self, a, ci, t):
        """Cheapest way back to a hub from location a: (ticks, battery, hub)."""
        key = (a, ci, t // 3)
        memo = self.dres if type(a) is int and 0 <= a < 1000 else self.rm
        r = memo.get(key)
        if r is None:
            best, bc = (99, INF, -1), INF
            for _, _, h in self.hpos:
                n, ne, le = self.leg(a, h, ci, t)
                e = ne * BASE[ci] + 0.035 * le
                c = e
                o = self.out.get(h)
                if o and o[0] <= t + n <= o[1]:
                    c += min(12.0, 0.5 * (o[1] - t - n))
                if c < bc:
                    bc, best = c, (n, e, h)
            r = memo[key] = best
        return r

    # ------------------------------------------------------------------------------------------------ plan value
    def ev(self, d, plan):
        """Discounted score of a drone's plan. A plan is a tuple of trips (hub key or None, order ids)."""
        key = (d.i, plan)
        r = self.em.get(key)
        if r is None:
            self.nev += 1
            st = self._state(d, plan)
            if st is None:
                r = -INF
            else:
                J, t, b, loc, cw = st
                rn, re, rh = self.res(loc, d.ci, t)
                if rn >= 99:
                    r = -INF
                else:
                    fade = (self.last - 15 - t) / 20.0
                    if fade > 0.0:
                        J -= self.mu * (rn + RC * (d.maxb - max(0.0, b - re)) / 9.0) * self.disc[t - self.t] * (fade if fade < 1.0 else 1.0)
                    r = J
            self.em[key] = r
        return r

    def _state(self, d, plan):
        """(score so far, tick, battery, location, weight on board) after flying `plan`; prefixes are shared via a cache."""
        if not plan:
            return 0.0, self.t, d.b, d.i, d.w
        key = (d.i, plan)
        r = self.sm.get(key, 0)
        if r == 0:
            prev = self._state(d, plan[:-1])
            r = self.sm[key] = None if prev is None else self._trip(d, prev, plan[-1], None)
        return r

    def _trip(self, d, prev, trip, trace):
        now, last = self.t, self.last
        disc, orders, leg = self.disc, self.o, self.leg
        ci = d.ci
        base, maxb = BASE[ci], d.maxb
        J, t, b, loc, cw = prev
        hub, seq = trip
        if hub is not None and hub >= 1000:                       # recon sweep
            n, ne, le = leg(loc, hub, ci, t)
            if n >= 99:
                return None
            e = ne * base + 0.035 * le
            t += n
            b -= e
            if t > last - 12 or b < self.res(hub, ci, t)[1] + MARG:
                return None
            return J + self.rv[hub] * disc[t - now] - LE * e, t, b, hub, cw
        ld = 0
        if hub is not None:
            n, ne, le = leg(loc, hub, ci, t)
            if n >= 99:
                return None
            e = ne * (base + 0.12 * cw) + 0.035 * le
            b -= e
            if b < 1.0:
                return None
            J -= LE * e
            t += n
            if n:
                loc = hub
            ld = 1
        w0 = 0.0
        for oid in seq:
            w0 += orders[oid].w
        c = gain = tries = 0
        while True:
            tl = t + c
            tt, w, E, V, l = tl + ld, w0, 0.0, 0.0, loc
            for oid in seq:
                o = orders[oid]
                n, ne, le = leg(l, oid, ci, tt)
                if n >= 99:
                    return None
                tt += n
                E += ne * (base + 0.12 * w) + 0.035 * le + 0.3
                if tt > o.exp or tt > last:
                    if o.avail:
                        return None
                    p = -0.2
                else:
                    p = o.val
                    if o.decay > 0.0:
                        f = 1.0 - o.decay * (tt - (tl if o.fl is None else o.fl))
                        p *= f if f > 0.35 else 0.35
                    if tt > o.dead:
                        p *= 225.0
                    else:
                        p *= 700.0 + o.early * (o.dead - tt)
                V += p * disc[tt - now]
                tt += 1
                w -= o.w
                l = oid
            re = self.res(l, ci, tt)[1]
            if tt <= last:
                q = 0.62 * (last + 1 - tt) + 0.3
                back = re if re < q else q
            else:
                back = 0.0
            need = E * 1.02 + back + MARG
            if need <= b + gain:
                break
            if need > maxb + 1e-9 or tries >= 3:
                return None
            if hub is None:                                       # carrying cargo but short of battery: charge first
                n, e, h = self.res(loc, ci, t)
                if n >= 99:
                    return None
                e += 0.12 * cw * n
                b -= e
                if b < 0.5:
                    return None
                J -= LE * e
                t += n
                hub = loc = h
                if trace is not None:
                    trace["via"] = h
                continue
            tries += 1
            ct = ceil((need - b) / 9.0 - 1e-9)
            gain = min(maxb - b, 9.0 * ct)
            c = self._charge_time(hub, t, ct, d)
            if c >= 99:
                return None
        if trace is not None:
            trace["c"] = c
        return J + V - LE * E, tt, b + gain - E, l, 0.0

    def _charge_time(self, h, t, ct, d):
        """Ticks until `ct` ticks of charge are done at hub h, counting outages and a busy pad queue."""
        wait = 0
        busy = self.busy.get(h, 0) - (1 if d.hub == h and d.status in ("CHARGING", "WAITING_PAD") else 0)
        if busy >= self.pads[h]:
            wait = 3 * (busy - self.pads[h] + 1)
        o = self.out.get(h)
        if o:
            s, e = o
            if s <= t + wait <= e or (t + wait < s < t + wait + ct):
                got = max(0, s - t) if t < s else 0
                return e + 1 - t + max(0, ct - got)
        return wait + ct

    # ------------------------------------------------------------------------------------------------ planner
    def _ins(self, d, plan, it):
        key = (d.i, plan, it)
        r = self.im.get(key)
        if r is None:
            r = self.im[key] = self._ins2(d, plan, it)
        return r

    def _ins2(self, d, plan, it):
        best, bp = -INF, None
        first = 1 if plan and d.cargo else 0
        if type(it) is int:                                           # recon zone
            for ti in range(first, len(plan) + 1):
                np = plan[:ti] + ((it, ()),) + plan[ti:]
                j = self.ev(d, np)
                if j > best:
                    best, bp = j, np
            return best, bp
        o = self.o[it]
        cap = d.cap + 1e-9
        if d.cargo:                                                   # cargo no trip wants still takes up room
            used = {q for tr in plan for q in tr[1]}
            cap -= sum(self.o[q].w for q in d.cargo if q in self.o and q not in used)
        if o.w > cap:
            return best, bp
        for ti in range(len(plan)):
            hub, seq = plan[ti]
            if hub != o.hk:
                if ti or hub is not None or not d.cargo or self._hub_gap(d, o.hk) > 160.0:
                    continue
            if len(seq) >= MAXB or sum(self.o[q].w for q in seq) + o.w > cap:
                continue
            for p in range(len(seq) + 1):
                np = plan[:ti] + ((o.hk, seq[:p] + (it,) + seq[p:]),) + plan[ti + 1:]
                j = self.ev(d, np)
                if j > best:
                    best, bp = j, np
        if len(plan) < MAXTRIPS + first:
            for ti in range(first, len(plan) + 1):
                np = plan[:ti] + ((o.hk, (it,)),) + plan[ti:]
                j = self.ev(d, np)
                if j > best:
                    best, bp = j, np
        return best, bp

    def _hub_gap(self, d, hk):
        x, y = self.loc[hk]
        return hypot(d.x - x, d.y - y)

    def _fill(self, plans, J, pool):
        """Best-first insertion of pooled items into the fleet plan. Returns the items left over."""
        ds = self.ds
        table = {}
        for it in pool:
            row = {}
            for d in ds:
                j, p = self._ins(d, plans[d.i], it)
                if p is not None:
                    row[d.i] = (j - J[d.i], p)
            table[it] = row
        left = list(pool)
        while left:
            bi, bd, bv = None, None, 1e-6
            for it in left:
                for i, (dv, p) in table[it].items():
                    if dv > bv:
                        bi, bd, bv = it, i, dv
            if bi is None or self.nev > self.cap:
                break
            J[bd] += bv
            plans[bd] = table[bi][bd][1]
            left.remove(bi)
            d = self.byi[bd]
            for it in left:
                j, p = self._ins(d, plans[bd], it)
                if p is None:
                    table[it].pop(bd, None)
                else:
                    table[it][bd] = (j - J[bd], p)
        return left

    @staticmethod
    def _items(plan, cargo):
        out = []
        for hub, seq in plan:
            if hub is not None and hub >= 1000:
                out.append(hub)
            for q in seq:
                if q not in cargo:
                    out.append(q)
        return out

    @staticmethod
    def _strip(plan, gone, cargo):
        """Remove items from a plan. A cargo trip whose new orders are all gone no longer needs its hub stop."""
        out = []
        for ti, (hub, seq) in enumerate(plan):
            if hub is not None and hub >= 1000:
                if hub not in gone:
                    out.append((hub, seq))
                continue
            ns = tuple(q for q in seq if q not in gone)
            if not ns:
                continue
            if ti == 0 and cargo and all(q in cargo for q in ns):
                hub = None
            out.append((hub, ns))
        return tuple(out)

    def _plan(self):
        ds = self.ds
        plans, J = {}, {}
        used = set()
        for d in ds:
            old = self.plans.get(d.id, ())
            p = []
            for ti, (hub, seq) in enumerate(old):
                if hub is not None and hub >= 1000:
                    if hub in self.rv and hub not in used:
                        p.append((hub, seq))
                        used.add(hub)
                    continue
                ns = tuple(q for q in seq if q in self.o and (q in d.cargo or (self.o[q].avail and self.o[q].hk == hub and q not in used)))
                if ns:
                    p.append((None if all(q in d.cargo for q in ns) else hub, ns))
                    used.update(ns)
            if d.cargo:
                rest = tuple(tr for tr in p if not any(q in d.cargo for q in tr[1]))
                top = [tr for tr in p if any(q in d.cargo for q in tr[1])]
                live = tuple(q for q in d.cargo if q in self.o)
                opts = [tuple(rest)]
                if top and top[0][0] is not None and set(live) <= set(top[0][1]):
                    opts.append((top[0],) + rest)
                if len(live) <= 4:
                    for m in range(len(live), 0, -1):
                        for pr in permutations(live, m):
                            opts.append(((None, pr),) + rest)
                elif top:
                    opts.append(((None, tuple(q for q in top[0][1] if q in d.cargo)),) + rest)
                bj, bp = -INF, None
                for q in opts:
                    j = self.ev(d, q)
                    if j > bj:
                        bj, bp = j, q
                if bp is None:
                    for q in [()] + [((None, pr),) for pr in permutations(live, min(2, len(live)))]:
                        j = self.ev(d, q)
                        if j > bj or bp is None:
                            bj, bp = j, q
                plans[d.i], J[d.i] = bp, bj
            else:
                p = tuple(p)
                j = self.ev(d, p)
                if j == -INF:
                    p = ()
                    j = self.ev(d, p)
                plans[d.i], J[d.i] = p, j
        used = set()
        for d in ds:
            used.update(self._items(plans[d.i], ()))
        free = [o for o in self.o.values() if o.avail and o.id not in used]
        free.sort(key=lambda o: (-o.pot, o.id))
        pool = [z for z in self.rv if z not in used] + [o.id for o in free[:POOL if self.work < WORK else 8]]
        left = self._fill(plans, J, pool)
        rng = self.rng
        for it in range(ITERS if self.spent < BUDGET and self.work < WORK else 0):
            if self.nev > self.cap or not ds:
                break
            items = [q for d in ds for q in self._items(plans[d.i], d.cargo)]
            if not items:
                break
            mode = it % 3
            if mode == 0:
                k = min(len(items), 2 + rng.randrange(4))
                gone = set(rng.sample(items, k))
            elif mode == 1:
                gone = set()
                for d in rng.sample(ds, min(2, len(ds))):
                    gone.update(self._items(plans[d.i], d.cargo))
            else:
                seed = items[rng.randrange(len(items))]
                sx, sy = self.loc[seed]
                near = sorted(items, key=lambda q: (hypot(self.loc[q][0] - sx, self.loc[q][1] - sy), str(q)))
                gone = set(near[: 3 + rng.randrange(3)])
            if not gone:
                continue
            p2, j2 = dict(plans), dict(J)
            for d in ds:
                np = self._strip(p2[d.i], gone, d.cargo)
                if np != p2[d.i]:
                    p2[d.i] = np
                    j2[d.i] = self.ev(d, np)
            if min(j2.values()) == -INF and min(J.values()) > -INF:
                continue
            l2 = self._fill(p2, j2, [q for q in items if q in gone] + left)
            if sum(j2.values()) > sum(J.values()) + 1e-9:
                plans, J, left = p2, j2, l2
        self.plans = {d.id: plans[d.i] for d in ds}
        return plans

    # ------------------------------------------------------------------------------------------------ pilot
    def _cert(self, x, y, b, w, ci, k):
        """True if a drone at (x, y) with battery b can still reach a hub cleanly, or simply outlast the match."""
        if self._outlast(x, y, b, k):
            return True
        calm, self.S = self.S, self.SR
        try:
            return self._home(x, y, b, w, ci, k)
        finally:
            self.S = calm

    def _home(self, x, y, b, w, ci, k):
        kk = min(k, H)
        base = BASE[ci] + 0.12 * w
        hs = sorted((hypot(x - hx, y - hy), h, hx, hy) for hx, hy, h in self.hpos)
        for dist, h, hx, hy in hs[:3]:
            if dist <= DOCK:
                return True
            if (dist - DOCK) * 0.05 > b:
                break
            for av in (False, True):
                n, ne, le, hits = self.fly(x, y, hx, hy, DOCK, ci, kk, av)
                if hits == 0 and ne * base + 0.035 * le + 0.5 + 0.12 * max(0, n - 9) <= b:
                    return True
        return False

    def _outlast(self, x, y, b, k):
        """True if a drone can simply hover at (x, y) from forecast tick k until the match ends."""
        left = self.last - (self.t + k) + 1
        if left <= 0:
            return b > 0.05
        if left > 60 or b < left * 0.6 + 0.1:
            return False
        for q in range(k, k + left):
            kk = q if q < H else H
            b -= 0.6
            for cx, cy, r in self.S[kk]:
                if hypot(x - cx, y - cy) <= r:
                    b -= 0.84
                    break
            for cx, cy, r in self.N[kk]:
                if hypot(x - cx, y - cy) <= r:
                    return False
            if b < 0.1:
                return False
        return True

    def _straight(self, px, py, qx, qy, rad, ci):
        """Ticks for a straight leg from now, or 99 if any hazard comes near it."""
        D = hypot(qx - px, qy - py)
        left = D - rad
        if left <= 0.0:
            return 0
        n = int(left / SPD[ci]) + 1
        for cx, cy, r, st, en in self.Z:
            if en >= 0 and st <= n + 3 and seg_dist(px, py, qx, qy, cx, cy) < r + 3.0:
                return 99
        for q in (0, min(H, n)):
            for cx, cy, r in self.S[q]:
                if seg_dist(px, py, qx, qy, cx, cy) < r + 8.0:
                    return 99
        ux, uy, v, k = (qx - px) / D, (qy - py) / D, SPD[ci], 0
        while left > 1e-9:
            wx, wy = self.W[k if k < H else H]
            dot = ux * wx + uy * wy
            left -= max(3.0, dot + sqrt(max(0.0, v * v - (wx * wx + wy * wy - dot * dot))))
            k += 1
        return k

    def _aim(self, d, x, y, rad, nxt):
        """Stop on the side of the target circle that is closest to the next stop, if that costs no extra tick."""
        n0 = self._straight(d.x, d.y, x, y, rad, d.ci)
        if n0 >= 99 or n0 == 0:
            return x, y, rad
        D, E = hypot(d.x - x, d.y - y), hypot(nxt[0] - x, nxt[1] - y)
        if E < 1.0 or D < 1.0:
            return x, y, rad
        ax, ay, bx, by = (d.x - x) / D, (d.y - y) / D, (nxt[0] - x) / E, (nxt[1] - y) / E
        R = min(rad - 0.45, E)
        for f in (1.0, 0.8, 0.6, 0.4, 0.2):
            gx, gy = x + R * (ax * (1 - f) + bx * f), y + R * (ay * (1 - f) + by * f)
            if self._straight(d.x, d.y, gx, gy, 0.4, d.ci) <= n0:
                return gx, gy, 0.4
        return x, y, rad

    def _go(self, d, x, y, rad, tag, dw=0.0, nxt=None):
        """Fly towards a point if that keeps a return certificate, otherwise retreat."""
        if nxt is not None and rad > 5.0:
            x, y, rad = self._aim(d, x, y, rad, nxt)
        ci, base = d.ci, BASE[d.ci] + 0.12 * d.w
        opts = []
        for av in (False, True):
            n, ne, le, hits = self.fly(d.x, d.y, x, y, rad, ci, 0, av)
            opts.append((hits, n + (ne * base + 0.035 * le) * 0.12 if n < 99 else 999.0, av))
        opts.sort()
        v = self._speed(d.x, d.y, ci, 0)
        for hits, cost, av in opts:
            tx, ty = self._cmd(d.x, d.y, x, y, rad, v, 0, av)
            nx, ny, m, dist, hit = self._step(d.x, d.y, tx, ty, v, 0)
            if hit and not self._in_zone(d.x, d.y):
                continue
            e = (base + 0.035 * dist) * m + 6.0 * hit
            k, w = 1, d.w
            if dw > 0.0 and hypot(nx - x, ny - y) <= rad:
                e += 0.72
                k, w = 2, d.w - dw
            if e < d.b - 0.05 and self._cert(nx, ny, d.b - e, w, ci, k):
                return {"type": "MOVE", "drone_id": d.id, "x": tx, "y": ty, "debug_label": tag}
        return self._retreat(d)

    def _in_zone(self, x, y):
        return any(hypot(x - cx, y - cy) <= r for cx, cy, r in self.N[0])

    def _retreat(self, d):
        if d.hub is not None:
            return self._park(d)
        ci, base = d.ci, BASE[d.ci] + 0.12 * d.w
        best, bc = None, INF
        for hx, hy, h in self.hpos:
            for av in (False, True):
                n, ne, le, hits = self.fly(d.x, d.y, hx, hy, DOCK, ci, 0, av)
                if n >= 99:
                    continue
                e = ne * base + 0.035 * le + 6.0 * hits
                c = e + 60.0 * hits + (1000.0 + 20 * (e - d.b) if e + 0.05 > d.b else 0.0)
                o = self.out.get(h)
                if o and o[0] <= self.t + n <= o[1]:
                    c += min(15.0, 0.6 * (o[1] - self.t - n))
                if c < bc:
                    bc, best = c, (hx, hy, av)
        if best is not None and bc >= 1000.0 and self._outlast(d.x, d.y, d.b, 0):
            return {"type": "IDLE", "drone_id": d.id, "debug_label": "outlast"}
        if best is None or bc >= 1000.0:                     # no clean way home: a zone probably covers the hub
            act = self._blocked(d, base)
            if act is not None:
                return act
        if best is None:
            return {"type": "IDLE", "drone_id": d.id, "debug_label": "hold"}
        v = self._speed(d.x, d.y, ci, 0)
        tx, ty = self._cmd(d.x, d.y, best[0], best[1], DOCK, v, 0, best[2])
        return {"type": "MOVE", "drone_id": d.id, "x": tx, "y": ty, "debug_label": "return"}

    def _blocked(self, d, base):
        """Every hub is out of reach without a no-fly hit. Hover until a zone ends if the battery allows it, otherwise
        cut straight through: a few hits cost less than losing the drone. None if neither works."""
        ci, zones = d.ci, self.Z
        v = self._speed(d.x, d.y, ci, 0)
        cut, cb = None, d.b - 0.3
        for hx, hy, h in self.hpos:
            self.Z = []                                      # ignore zones while steering; hits are still counted
            try:
                n, ne, le, hits = self.fly(d.x, d.y, hx, hy, DOCK, ci, 0, False)
                tx, ty = self._cmd(d.x, d.y, hx, hy, DOCK, v, 0, False)
            finally:
                self.Z = zones
            if n >= 99:
                continue
            e = ne * base + 0.035 * le
            ends = [en for cx, cy, r, st, en in zones if seg_dist(d.x, d.y, hx, hy, cx, cy) <= r + 3.0]
            wait = max(ends) + 2 - n if ends else 0
            if wait > 0 and d.b >= 0.6 * wait + 1.15 * e + 3.0 and self._calm(d.x, d.y, wait):
                return {"type": "IDLE", "drone_id": d.id, "debug_label": "wait_zone"}
            if e + 6.0 * hits < cb:
                cb, cut = e + 6.0 * hits, (tx, ty)
        if cut is None:
            return None
        return {"type": "MOVE", "drone_id": d.id, "x": cut[0], "y": cut[1], "debug_label": "cut_through"}

    def _calm(self, x, y, ticks):
        """True if no storm or active zone touches (x, y) for the next `ticks` ticks."""
        for k in range(min(H, ticks) + 1):
            for cx, cy, r in self.S[k] + self.N[k]:
                if hypot(x - cx, y - cy) <= r + 1.0:
                    return False
        return True

    def _park(self, d, tag="charge"):
        if d.b < d.maxb - 0.01:
            return {"type": "CHARGE", "drone_id": d.id, "hub_id": self.hid[d.hub], "debug_label": tag}
        return {"type": "IDLE", "drone_id": d.id, "debug_label": "ready"}

    def _act(self, d, plan):
        drops = [self.o[q] for q in d.cargo if q in self.o]
        here = [o for o in drops if hypot(o.x - d.x, o.y - d.y) <= 19.99]
        if here:
            here.sort(key=lambda q: (-q.val, q.id))
            m = 2.4 if any(hypot(d.x - cx, d.y - cy) <= r for cx, cy, r in self.S[0]) else 1.0
            zone = d.hub is None and self._in_zone(d.x, d.y)
            pick = None
            for o in here:
                if zone and o.val * 700 <= 6.25:
                    continue
                if d.hub is not None or self._cert(d.x, d.y, d.b - 0.3 * m, d.w - o.w, d.ci, 1):
                    pick = o
                    break
            if pick is None and not zone and not self._cert(d.x, d.y, d.b, d.w, d.ci, 0):    # too weak to fly home loaded
                o = max(here, key=lambda q: (q.w, q.id))
                hd = min(hypot(d.x - hx, d.y - hy) for hx, hy, _ in self.hpos)
                if 0.12 * o.w * hd / SPD[d.ci] > 0.3 * m and d.b > 0.3 * m + 0.05:
                    pick = o
            if pick is not None:
                return {"type": "DELIVER", "drone_id": d.id, "order_id": pick.id, "debug_label": "deliver"}
        if d.hub is not None and drops:
            used = {q for tr in plan for q in tr[1]}
            dead = [o.id for o in drops if o.id not in used]
            if dead:                                                  # hand unwanted cargo back so another drone can take it
                return {"type": "UNLOAD", "drone_id": d.id, "hub_id": self.hid[d.hub], "order_ids": dead, "debug_label": "relay_unload"}
        if not plan:
            if d.hub is not None:
                return self._park(d)
            return self._retreat(d)
        hub, seq = plan[0]
        if hub is not None and hub >= 1000:
            x, y = self.loc[hub]
            return self._go(d, x, y, SENS[d.ci] - 1.0, "recon")
        tr = {}
        self._trip(d, (0.0, self.t, d.b, d.i, d.w), plan[0], tr)
        if hub is None:
            if "via" in tr or "c" not in tr:
                if d.hub is not None:
                    return self._park(d, "cargo_charge")
                h = tr.get("via")
                if h is None:
                    return self._retreat(d)
                return self._go(d, self.loc[h][0], self.loc[h][1], DOCK, "charge_stop")
            if len(seq) > 1:
                nxt = self.loc[seq[1]]
            elif len(plan) > 1:
                nxt = self.loc[plan[1][0]]
            else:
                nxt = self.loc[self.res(seq[0], d.ci, self.t)[2]]
            return self._to_drop(d, seq[0], nxt)
        if d.hub != hub:
            if self._hub_gap(d, hub) > DOCK:
                return self._go(d, self.loc[hub][0], self.loc[hub][1], DOCK, "to_" + self.hid[hub], 0.0, self.loc[seq[0]])
        if tr.get("c", 1) > 0:
            return {"type": "CHARGE", "drone_id": d.id, "hub_id": self.hid[hub], "debug_label": "charge"}
        new = [q for q in seq if q not in d.cargo]
        return {"type": "LOAD", "drone_id": d.id, "hub_id": self.hid[hub], "order_ids": new, "debug_label": f"load_{len(new)}"}

    def _to_drop(self, d, oid, nxt):
        o = self.o[oid]
        tg = self._target(oid, d.ci, int(hypot(o.x - d.x, o.y - d.y) / SPD[d.ci]))
        if tg is None:
            return self._retreat(d)
        return self._go(d, tg[0], tg[1], tg[2], "to_" + oid, o.w, nxt)

    # ------------------------------------------------------------------------------------------------ one tick
    def _decide(self, s):
        self.t = s["tick"]
        self._forecast(s)
        self.dm, self.dres, self.em, self.im, self.sm = {}, {}, {}, {}, {}
        self.nev, self.cap = 0, EVALS if self.spent < BUDGET and self.work < WORK else 400
        t = self.t
        self.out = {}
        for h in s["hubs"]:
            k = self.hk[h["id"]]
            if h["power_status"] == "OUTAGE":
                self.out[k] = (t, h["blackout_end"])
            elif h["power_status"] == "WARNING":
                self.out[k] = (t + h["blackout_in"], h["blackout_end"])
        outsig = tuple(sorted((k, v[1]) for k, v in self.out.items()))
        if outsig != getattr(self, "outsig", None):
            self.outsig = outsig
            self.rm.clear()
        for q in s["orders"]:
            if q["id"] not in self.seen:
                self.seen.add(q["id"])
                self.total += q["base_reward"] * PRIO.get(q["priority"], 1.0)
        # orders arrive at a steady rate until about tick 205, so the map's total value can be projected
        scale = (100.0 + 2 * t) / (TOTAL * 100.0 + 2 * max(t, 1) * self.total / min(1.0, max(t, 1) / 205.0))
        self.o = {}
        for q in s["orders"]:
            o = Order()
            o.id, o.x, o.y, o.w = q["id"], q["x"], q["y"], q["weight"]
            o.hk = self.hk[q["hub_id"]]
            o.val = q["base_reward"] * PRIO.get(q["priority"], 1.0) * scale
            o.dead, o.exp, o.spawn = q["deadline_tick"], q["expire_tick"], q["spawn_tick"]
            o.early = 60.0 / max(1, o.dead - o.spawn) if q["priority"] != "STANDARD" else 0.0
            o.decay = q["decay_rate"] if q["perishable"] else 0.0
            o.fl = q["first_loaded_tick"]
            o.avail = q["status"] == "AVAILABLE"
            hx, hy = self.loc[o.hk]
            tk = hypot(o.x - hx, o.y - hy) / 35.0
            late = t + tk > o.dead
            o.pot = 0.0 if t + tk > o.exp or t + tk > self.last else o.val * (225.0 if late else 700.0) / (8.0 + tk)
            self.o[o.id] = o
            self.loc[o.id] = (o.x, o.y)
        self.rv = {}
        for z in s["recon_zones"]:
            k = self.zkey.setdefault(z["id"], 1000 + len(self.zkey))
            self.loc[k] = (z["x"], z["y"])
            if t <= self.last - 30:
                self.rv[k] = RECON * z["hidden_order_count"]
        self.ds, self.byi, self.busy = [], {}, {}
        for i, q in enumerate(s["drones"]):
            if q["crashed"]:
                continue
            d = Drone()
            d.id, d.i, d.ci = q["id"], i, CLASSES.index(q["drone_class"])
            d.x, d.y, d.b, d.w = q["x"], q["y"], q["battery"] - 0.001, q["payload_weight"]
            d.cargo, d.cap, d.maxb, d.status = tuple(q["cargo"]), q["max_payload"], q["max_battery"], q["status"]
            d.hub = None
            for hx, hy, h in self.hpos:
                if hypot(d.x - hx, d.y - hy) <= 24.99:
                    d.hub = h
                    break
            if d.hub is not None and d.status in ("CHARGING", "WAITING_PAD"):
                self.busy[d.hub] = self.busy.get(d.hub, 0) + 1
            self.loc[i] = (d.x, d.y)
            self.ds.append(d)
            self.byi[i] = d
        # live price of drone time: cheap while drones are idle, full price once everyone has work
        self.mu = MU * max(MUL, 1.0 - self.idle / (SL * max(1, len(self.ds))))
        plans = self._plan()
        self.spent += self.nev
        idle = sum(1 for d in self.ds if not plans[d.i] and d.hub is not None and d.b > 0.6 * d.maxb)
        self.idle += 0.5 * (idle - self.idle)
        return [self._act(d, plans[d.i]) for d in self.ds]
