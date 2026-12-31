"""Compact room-factored egocentric state representation for ComplexEnv.

Extracts:
  1. High-level task phase & handoff context (carrying status, door lock status,
     box-blocking-door-2 status, room-3 box readiness), and `aux`, a small integer
     of handoff predicates (0/1 proximity flags; 0..2 in phase 63; the goal's side,
     0..4, in phase 62) to eliminate inter-phase value aliasing.
  2. Current-room landmark relative displacement rotated into the agent's
     egocentric frame (fwd, right), clipped to +/-3 in object-drop positioning
     phases and +/-2 in pure navigation phases.
  3. Immediate 1-cell local perception (front tile, left/right passability, and
     whether the front cell is a doorway threshold when carrying an object).

  4. `kblk`: whether the key lies on a cell next to door 2 (either side) while
     both doors are open, i.e. whether that doorway is blocked by the key.

Pure stateless function of `obs` alone: no memory, no path search, no action choice.
"""

DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
LOCKED = 0
OPEN = 2
DOOR_1_X = 6
DOOR_2_X = 12


def _clip(val, limit):
    if val > limit:
        return limit
    if val < -limit:
        return -limit
    return val


def _ego(ax, ay, adir, tx, ty):
    """Rotate displacement (tx - ax, ty - ay) into the agent's facing frame."""
    dx = tx - ax
    dy = ty - ay
    if adir == 0:
        return dx, dy
    if adir == 1:
        return dy, -dx
    if adir == 2:
        return -dx, -dy
    return -dy, dx


def _cell_clear(x, y, obs):
    """Return 1 if cell (x, y) is walkable (not a wall, closed door, or object)."""
    if x <= 0 or x >= 18 or y <= 0 or y >= 6:
        return 0
    if x == DOOR_1_X:
        return 1 if (y == obs["door_1_y"] and obs["door_1"] == OPEN) else 0
    if x == DOOR_2_X:
        return 1 if (y == obs["door_2_y"] and obs["door_2"] == OPEN) else 0
    if (x == obs["key_x"] and y == obs["key_y"]) or \
       (x == obs["box_x"] and y == obs["box_y"]) or \
       (x == obs["ball_x"] and y == obs["ball_y"]):
        return 0
    return 1


def _room_landmark(ax, tx, ty, d1y, d2y):
    """Project an out-of-room target to the connecting doorway of the current room."""
    if ax == DOOR_1_X:
        if tx >= 7:
            return 7, d1y, 1
        if tx <= 5:
            return 5, d1y, 1
        return DOOR_1_X, d1y, 1
    if ax == DOOR_2_X:
        if tx >= 13:
            return 13, d2y, 1
        if tx <= 11:
            return 11, d2y, 1
        return DOOR_2_X, d2y, 1
    if ax <= 5 and tx >= DOOR_1_X:
        return DOOR_1_X, d1y, 1
    if ax >= 13 and tx <= DOOR_2_X:
        return DOOR_2_X, d2y, 1
    if 7 <= ax <= 11:
        if tx <= DOOR_1_X:
            return DOOR_1_X, d1y, 1
        if tx >= DOOR_2_X:
            return DOOR_2_X, d2y, 1
    return tx, ty, 0


def state(obs):
    """The state of our Q-table: a dict, made purely from the current observation."""
    ax, ay, adir = obs["agent_x"], obs["agent_y"], obs["agent_dir"]
    kx, ky = obs["key_x"], obs["key_y"]
    bx, by = obs["box_x"], obs["box_y"]
    lx, ly = obs["ball_x"], obs["ball_y"]
    bib = obs["ball_in_box"]
    d1, d2 = obs["door_1"], obs["door_2"]
    d1y, d2y = obs["door_1_y"], obs["door_2_y"]
    gx, gy = obs["goal_x"], obs["goal_y"]

    # Carried item: 0=none, 1=key, 2=box, 3=ball
    if kx == -1:
        carry = 1
    elif bx == -1:
        carry = 2
    elif lx == -1 and bib == 0:
        carry = 3
    else:
        carry = 0

    box_blocking_d2 = 1 if (bx == 11 and by == d2y) else 0
    aux = 0

    # 1. Task phase, relevant target landmark, and anti-aliasing handoff bit (aux)
    if bib == 1:
        phase = 7
        tx, ty = gx, gy
    elif d1 == LOCKED:
        if carry == 1:
            phase = 1
            tx, ty = DOOR_1_X, d1y
        else:
            phase = 0
            tx, ty = kx, ky
    elif d2 == LOCKED:
        if box_blocking_d2 == 1:
            if carry == 1:
                phase = 2
                tx, ty = bx, by
            else:
                phase = 3
                tx, ty = bx, by
                # Whether the key was placed near the box (within Manhattan distance 2)
                aux = 1 if (kx >= 7 and abs(kx - bx) + abs(ky - by) <= 2) else 0
        else:
            if carry == 2:
                phase = 4
                tx, ty = kx, ky
                aux = 1 if (ax >= 10 and abs(ax - 11) + abs(ay - d2y) <= 2) else 0
            elif carry == 1:
                phase = 5
                tx, ty = DOOR_2_X, d2y
                aux = 1 if (bx >= 10 and abs(bx - 11) + abs(by - d2y) <= 2) else 0
            else:
                phase = 40
                tx, ty = kx, ky
                aux = 1 if (bx >= 10 and abs(bx - 11) + abs(by - d2y) <= 2) else 0
    else:
        # Both doors unlocked, ball not yet in box
        if carry == 3:
            phase = 64
            tx, ty = bx, by
        elif carry == 2:
            phase = 62
            tx, ty = lx, ly
            # Egocentric side of goal when near the ball in Room 3
            if ax >= 13 and abs(ax - lx) + abs(ay - ly) <= 2:
                gf, gr = _ego(ax, ay, adir, gx, gy)
                if gr > 0:
                    aux = 1
                elif gr < 0:
                    aux = 2
                elif gf > 0:
                    aux = 3
                else:
                    aux = 4
        elif bx < 13 and lx >= 14:
            # Ball lies deep in Room 3 while box is still in Room 1/2
            phase = 60 if carry == 1 else 61
            tx, ty = bx, by
        else:
            if carry == 1:
                phase = 65
                tx, ty = lx, ly
            else:
                phase = 63
                tx, ty = lx, ly
                if bx >= 13:
                    aux = 1 if (abs(bx - lx) + abs(by - ly) <= 2) else 0
                else:
                    aux = 2

    # 2. Room-projected egocentric relative coordinates
    wx, wy, is_door_wp = _room_landmark(ax, tx, ty, d1y, d2y)
    fwd, right = _ego(ax, ay, adir, wx, wy)

    if is_door_wp == 0:
        wp_door = 0
    elif ax <= DOOR_1_X or (7 <= ax <= 11 and tx <= DOOR_1_X):
        wp_door = 1 if d1 == OPEN else 2
    else:
        wp_door = 1 if d2 == OPEN else 2

    # 3. Local 1-cell perception around the agent
    front = obs["front"]
    if bib == 0 and carry == 0 and front == "goal":
        front = "empty"

    dx_f, dy_f = DIRS[adir]
    dx_l, dy_l = DIRS[(adir - 1) % 4]
    dx_r, dy_r = DIRS[(adir + 1) % 4]
    fx, fy = ax + dx_f, ay + dy_f
    l_clr = _cell_clear(ax + dx_l, ay + dy_l, obs)
    r_clr = _cell_clear(ax + dx_r, ay + dy_r, obs)
    f_doorway = 1 if (carry != 0 and (
        (fx == 5 and fy == d1y) or (fx == 7 and fy == d1y) or
        (fx == 11 and fy == d2y) or (fx == 13 and fy == d2y)
    )) else 0

    lim = 3 if (phase == 2 or phase == 62) else 2

    # kblk: the key blocks the doorway of door 2 (a fact about the current observation, like box_blocking_d2)
    kblk = 0
    if d1 == OPEN and d2 == OPEN and kx != -1:
        kblk = 1 if ((kx == 11 or kx == 13) and ky == d2y) else 0

    return {
        "phase": phase,
        "aux": aux,
        "wp_door": wp_door,
        "fwd": _clip(fwd, lim),
        "right": _clip(right, lim),
        "front": front,
        "l_clr": l_clr,
        "r_clr": r_clr,
        "f_doorway": f_doorway,
        "kblk": kblk,
    }
