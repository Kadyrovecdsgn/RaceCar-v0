# %%
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces


# %%
class RaceCarEnv(gym.Env):
    """
    RaceCar-v0 — 2D аркадная гонка в духе Road Fighter / Spy Hunter.

    Машина едет по многополосной трассе, мир «скроллится» навстречу. Нужно
    объезжать препятствия, следить за топливом и выбирать скорость.
    С пройденным расстоянием сложность растёт (уровни, см. _difficulty).

    ДЕЙСТВИЯ (Discrete(5)):
        0 — влево, 1 — прямо (ничего не менять), 2 — вправо,
        3 — разгон (+1 к скорости), 4 — торможение (-1 к скорости)

    НАБЛЮДЕНИЕ (Box, float32, [0, 1], размер 3 + 2*view_ahead*n_lanes):
        [полоса/(n_lanes-1), скорость/max_speed, топливо/100,
         сетка препятствий (view_ahead x n_lanes), сетка канистр (view_ahead x n_lanes)]
        Строка 0 сетки — ближайший ряд перед машиной.
        Агент видит только view_ahead клеток вперёд -> частичная наблюдаемость (POMDP).
        Не наблюдаются: расстояние/уровень, всё за горизонтом видимости,
        «намерение» препятствия (будет ли оно перестраиваться).

    НАГРАДА:
        +0.02 * скорость   за пройденное расстояние
        +0.5               за каждый проеханный ряд препятствий
        +1.0               за подобранную канистру
        -0.5               за удар о бортик (и падение скорости)
        -10                за столкновение (конец эпизода)
        -5                 за остановку из-за пустого бака (конец эпизода)
        +20                за финиш (если задана track_length)

    ОКОНЧАНИЕ: terminated — авария / нет топлива / финиш;
               truncated — достигнут max_episode_steps.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 10}

    LEFT, STRAIGHT, RIGHT, ACCEL, BRAKE = range(5)
    MAX_LEVEL = 10        # после этого уровня сложность больше не растёт
    FUEL_MAX = 100.0
    FUEL_PICKUP = 30.0

    def __init__(self, render_mode=None, n_lanes=5, view_ahead=15, max_speed=4,
                 level_length=150, track_length=3000, max_episode_steps=2000,
                 sensor_noise=0.0):
        super().__init__()
        assert n_lanes >= 3 and max_speed >= 2 and view_ahead >= 12
        self.render_mode = render_mode
        self.n_lanes = n_lanes
        self.view_ahead = view_ahead
        self.max_speed = max_speed
        self.level_length = level_length
        self.track_length = track_length          # None -> бесконечная трасса
        self.max_episode_steps = max_episode_steps
        self.sensor_noise = sensor_noise          # вероятность ошибки датчика на клетку

        self.action_space = spaces.Discrete(5)
        obs_dim = 3 + 2 * view_ahead * n_lanes
        self.observation_space = spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32)

    # ---------------------------------------------------------------- сложность
    def _difficulty(self, dist):
        """Уровень сложности по пройденному расстоянию."""
        return min(int(dist // self.level_length), self.MAX_LEVEL)

    def _min_speed(self, lvl):          # на высоких уровнях тормозить сильно нельзя
        return min(self.max_speed - 1, 1 + lvl // 3)

    def _gap_range(self, lvl):          # расстояние между рядами препятствий
        lo = max(self.max_speed + 1, 10 - lvl)   # >= max_speed+1: ряды не «слипаются» в один тик
        hi = max(lo + 2, 18 - 2 * lvl)
        return lo, hi

    def _max_blocked(self, lvl):        # сколько полос перекрыто в ряду (свободны минимум две)
        return min(self.n_lanes - 2, 1 + lvl // 2)

    def _swerve_prob(self, lvl):        # вероятность, что машина-препятствие перестроится
        return 0.0 if lvl < 2 else min(0.4, 0.08 * (lvl - 1))

    def _fuel_spacing(self, lvl):       # канистры встречаются всё реже
        return 100 + 5 * lvl

    def _fuel_burn(self, speed, lvl):   # расход за тик
        return (0.1 + 0.1 * speed) * (1.0 + 0.03 * lvl)

    # ---------------------------------------------------------------- генерация
    def _spawn_rows(self):
        """Достраивает трассу вперёд за горизонт видимости."""
        n = self.n_lanes
        while self._gen_y < self.view_ahead + 25:
            lo, hi = self._gap_range(self._difficulty(self.distance + self._gen_y))
            self._gen_y += int(self.np_random.integers(lo, hi + 1))
            y = self._gen_y
            lvl = self._difficulty(self.distance + y)

            kmax = self._max_blocked(lvl)
            k = int(self.np_random.integers(max(1, kmax - 1), kmax + 1))

            # Гарантия проходимости: в новом ряду должна быть свободная полоса,
            # достижимая (±1 полоса) из свободных полос предыдущего ряда.
            for _ in range(10):
                blocked = set(int(b) for b in self.np_random.choice(n, size=k, replace=False))
                free = [l for l in range(n) if l not in blocked]
                reach = {f for f in free if any(abs(f - r) <= 1 for r in self._reach)}
                if reach:
                    break
            else:
                r0 = min(self._reach)
                others = [l for l in range(n) if l != r0]
                blocked = {int(self.np_random.choice(others))}
                free = [l for l in range(n) if l not in blocked]
                reach = {f for f in free if any(abs(f - r) <= 1 for r in self._reach)}
            self._reach = reach

            p_sw = self._swerve_prob(lvl)
            for l in blocked:
                self.obstacles.append({
                    "lane": l, "y": y, "row": self._row_id,
                    "swerve": bool(self.np_random.random() < p_sw),
                    "trig": int(self.np_random.integers(10, 14)),   # дистанция, на которой перестроится
                    "done": False,
                })
            self._row_id += 1

            if self.distance + y >= self._next_fuel:
                self.pickups.append({"lane": int(self.np_random.choice(free)), "y": y})
                self._next_fuel = self.distance + y + self._fuel_spacing(lvl)

    def _update_swervers(self):
        """Машины-«шашечники» один раз перестраиваются в соседнюю свободную полосу."""
        for o in self.obstacles:
            if o["swerve"] and not o["done"] and 0 < o["y"] <= o["trig"]:
                o["done"] = True
                busy = {p["lane"] for p in self.pickups if p["y"] == o["y"]}
                busy |= {q["lane"] for q in self.obstacles if q["y"] == o["y"] and q is not o}
                cand = [l for l in (o["lane"] - 1, o["lane"] + 1)
                        if 0 <= l < self.n_lanes and l not in busy]
                if cand:
                    o["lane"] = int(self.np_random.choice(cand))

    # ---------------------------------------------------------------- Gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.car_lane = self.n_lanes // 2
        self.speed = 2
        self.fuel = self.FUEL_MAX
        self.distance = 0
        self.t = 0
        self.crashed = False
        self.obstacles, self.pickups = [], []
        self._row_id = 0
        self._gen_y = self.view_ahead
        self._reach = set(range(self.n_lanes))
        self._next_fuel = 60
        self._reason = None
        self._spawn_rows()
        return self._get_obs(), self._info()

    def step(self, action):
        action = int(action)
        reward, terminated = 0.0, False
        lvl = self._difficulty(self.distance)

        # 1) действие агента
        bump = False
        if action == self.LEFT:
            if self.car_lane == 0: bump = True
            else: self.car_lane -= 1
        elif action == self.RIGHT:
            if self.car_lane == self.n_lanes - 1: bump = True
            else: self.car_lane += 1
        elif action == self.ACCEL:
            self.speed = min(self.max_speed, self.speed + 1)
        elif action == self.BRAKE:
            self.speed = max(self._min_speed(lvl), self.speed - 1)
        if bump:
            self.speed = max(self._min_speed(lvl), self.speed - 1)
            reward -= 0.5

        # 2) мир движется навстречу; проверка столкновений «по отрезку» (без туннелирования)
        v = self.speed
        self.distance += v
        self._gen_y -= v
        reward += 0.02 * v
        passed_rows = set()
        for o in self.obstacles:
            prev = o["y"]
            o["y"] -= v
            if prev > 0 >= o["y"]:
                if o["lane"] == self.car_lane:
                    self.crashed = True
                else:
                    passed_rows.add(o["row"])
        for p in self.pickups:
            prev = p["y"]
            p["y"] -= v
            if prev > 0 >= p["y"] and p["lane"] == self.car_lane:
                self.fuel = min(self.FUEL_MAX, self.fuel + self.FUEL_PICKUP)
                reward += 1.0
        self.obstacles = [o for o in self.obstacles if o["y"] > 0]
        self.pickups = [p for p in self.pickups if p["y"] > 0]
        reward += 0.5 * len(passed_rows)

        # 3) топливо, уровень, ограничение минимальной скорости
        lvl = self._difficulty(self.distance)
        self.fuel -= self._fuel_burn(v, lvl)
        self.speed = max(self.speed, self._min_speed(lvl))

        # 4) завершение
        if self.crashed:
            reward, terminated, self._reason = -10.0, True, "crash"
        elif self.fuel <= 0:
            self.fuel = 0.0
            reward, terminated, self._reason = reward - 5.0, True, "out_of_fuel"
        elif self.track_length is not None and self.distance >= self.track_length:
            reward, terminated, self._reason = reward + 20.0, True, "finish"

        # 5) динамика трассы
        self._update_swervers()
        self._spawn_rows()

        self.t += 1
        truncated = (not terminated) and self.t >= self.max_episode_steps
        return self._get_obs(), float(reward), terminated, truncated, self._info()

    # ---------------------------------------------------------------- наблюдение
    def _grids(self):
        H, L = self.view_ahead, self.n_lanes
        g_obs, g_fuel = np.zeros((H, L), np.float32), np.zeros((H, L), np.float32)
        for o in self.obstacles:
            if 1 <= o["y"] <= H:
                g_obs[o["y"] - 1, o["lane"]] = 1.0
        for p in self.pickups:
            if 1 <= p["y"] <= H:
                g_fuel[p["y"] - 1, p["lane"]] = 1.0
        return g_obs, g_fuel

    def _get_obs(self):
        g_obs, g_fuel = self._grids()
        q = self.sensor_noise
        if q > 0:   # шумный датчик: пропуски (q) и «призраки» (q/4)
            miss = (self.np_random.random(g_obs.shape) < q) & (g_obs == 1)
            ghost = (self.np_random.random(g_obs.shape) < q / 4) & (g_obs == 0)
            g_obs = g_obs - miss + ghost
        head = [self.car_lane / (self.n_lanes - 1), self.speed / self.max_speed,
                self.fuel / self.FUEL_MAX]
        return np.concatenate([head, g_obs.ravel(), g_fuel.ravel()]).astype(np.float32)

    def _info(self):
        return {"distance": self.distance, "level": self._difficulty(self.distance),
                "speed": self.speed, "fuel": round(self.fuel, 1), "reason": self._reason}

    # ---------------------------------------------------------------- рендер
    def render(self):
        """ASCII/emoji-кадр. На рендере видны типы препятствий: 🚧 статичное, 🚕 перестраивающееся
        (агент это различие НЕ наблюдает)."""
        H, L = self.view_ahead, self.n_lanes
        out = "🏁 RACE CAR GYM 🏁\n"
        for y in range(H, -1, -1):
            row = ["⬛"] * L
            for p in self.pickups:
                if p["y"] == y: row[p["lane"]] = "⛽"
            for o in self.obstacles:
                if o["y"] == y: row[o["lane"]] = "🚕" if o["swerve"] else "🚧"
            if y == 0:
                row[self.car_lane] = "💥" if self.crashed else "🚘"
            out += "|" + "".join(row) + "|\n"
        bar = "█" * int(self.fuel / self.FUEL_MAX * 20)
        out += "=" * (2 * L + 2) + "\n"
        out += (f"Дистанция: {self.distance} | Уровень: {self._difficulty(self.distance)} | "
                f"Скорость: {self.speed}\nТопливо: [{bar:<20}] {self.fuel:5.1f}\n")
        return out


# Регистрация, чтобы создавать окружение через gym.make("RaceCar-v0")
if "RaceCar-v0" not in gym.registry:
    gym.register(id="RaceCar-v0", entry_point=RaceCarEnv)


# %%
def heuristic_policy(env, obs, target_speed=3):
    """
    Простой «эксперт» для сравнения: планирование по видимой сетке (динамическое программирование
    по полосам). Для каждого видимого ряда считаем, через сколько тиков машина его пересечёт,
    и выбираем полосу, которая безопасна на всём горизонте видимости и по возможности ведёт к канистре.
    """
    L, H = env.n_lanes, env.view_ahead
    lane = int(round(obs[0] * (L - 1)))
    speed = max(1, int(round(obs[1] * env.max_speed)))
    g_obs = obs[3:3 + H * L].reshape(H, L) > 0.5
    g_fuel = obs[3 + H * L:].reshape(H, L) > 0.5

    T = -(-H // speed)
    blocked = [set() for _ in range(T + 2)]
    fuel_at = [set() for _ in range(T + 2)]
    for k in range(H):
        t = -(-(k + 1) // speed)
        for l in range(L):
            if g_obs[k, l]: blocked[t].add(l)
            if g_fuel[k, l]: fuel_at[t].add(l)

    NEG = -1e9
    V = [[0.0] * L for _ in range(T + 2)]
    for t in range(T, 0, -1):
        for l in range(L):
            if l in blocked[t]:
                V[t][l] = NEG
                continue
            gain = (10.0 if l in fuel_at[t] else 0.0) - 0.05 * abs(l - (L - 1) / 2)
            V[t][l] = gain + max(V[t + 1][m] for m in (l - 1, l, l + 1) if 0 <= m < L)

    options = [m for m in (lane, lane - 1, lane + 1) if 0 <= m < L]   # при равенстве — остаёмся
    best = max(options, key=lambda m: V[1][m])
    if best < lane: return env.LEFT
    if best > lane: return env.RIGHT
    if speed < target_speed: return env.ACCEL
    if speed > target_speed: return env.BRAKE
    return env.STRAIGHT


def run_episodes(policy_fn, n_episodes=20, seed=0, **env_kwargs):
    """Прогон нескольких эпизодов, возвращает список (return, distance, level, reason, steps)."""
    env = RaceCarEnv(**env_kwargs)
    results = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        total, done, steps = 0.0, False, 0
        while not done:
            obs, r, term, trunc, info = env.step(policy_fn(env, obs))
            total += r
            steps += 1
            done = term or trunc
        results.append((total, info["distance"], info["level"], info["reason"] or "timeout", steps))
    return results


def summarize(name, results):
    R = np.array([r[0] for r in results]); D = np.array([r[1] for r in results])
    Lv = np.array([r[2] for r in results])
    reasons = {k: sum(1 for r in results if r[3] == k) for k in {r[3] for r in results}}
    print(f"{name:<24} return={R.mean():7.1f}±{R.std():5.1f} | dist={D.mean():7.0f} | "
          f"level={Lv.mean():4.1f} | {reasons}")
