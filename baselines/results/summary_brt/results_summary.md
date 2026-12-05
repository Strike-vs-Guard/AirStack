# BRTs in one room: PixelHJ's governed reference vs OFTDA

Computed 2026-12-04. Room 182 (PixelHJ validation seed: 8 × 8 × 8 m, 4 pillars, 8 beams, 19 spheres), the drone
moving along +x at 1, 2 and 3 m/s. Both methods use the same failure set and a 4 s horizon. Method notes,
choices and run commands: [../../brt/README.md](../../brt/README.md).

## Takeaways

1. **OFTDA's BRT is too small.** With no disturbance it is the failure set plus a few centimetres: 36 % of the
   room at every speed, against the failure set's 35 %. It calls safe 49 %, 59 % and 63 % of our BRT at 1, 2 and
   3 m/s. Its model makes speed a control, so the drone can stop at once from any speed.
2. **Without a disturbance OFTDA's BRT does not change with speed** (182, 185, 185 m³). Ours grows from 69 % to
   87 % and 97 % of the room.
3. **With a disturbance, OFTDA's BRT shrinks as speed rises** (75 %, 50 %, 48 % at d = 1 m/s), the opposite of
   physics. A higher v_max only gives the model more control to push back with. At 1 m/s it is larger than ours
   (49 m³ that ours calls safe), because there v_max equals the disturbance and the model can't outrun a push.
4. **The positions OFTDA wrongly calls safe really crash.** On PixelHJ's PX4 model of the AirStack drone,
   stopping from the positions OFTDA calls safe collides 4–27 % of the time (setpoint dropped to 0) or 0.4–23 %
   (braking at 6 m/s²). From the positions ours calls safe, no rollout collided at any speed.
5. **OFTDA solves in about 3 s per speed; ours took 306 s, but one solve covers every velocity.** OFTDA needs a new
   solve for each v_max, and its state has no velocity in it. Ours was timed on the OSMO cluster GPU, OFTDA on the
   RTX 5090 here, so the times are not like for like.

## Volume

Slices: positions on a 0.05 m grid over the room. Ours at u = (v, 0, 0) and ζ = 0.03 m (the tube in steady
flight); OFTDA at heading 0 with v_max = v. Failure set: 178.9 m³ (35 % of the 512 m³ room).

| Method | v (m/s) | BRT (m³) | BRT share of room | Beyond failure set (m³) | IoU with ours | Ours' BRT it calls safe (m³) | Share of ours' BRT called safe | Unsafe where ours is safe (m³) |
|---|---|---|---|---|---|---|---|---|
| **Ours** | 1 | 352.9 | 68.9 % | 174.0 | 1 | – | – | – |
| **Ours** | 2 | 446.7 | 87.2 % | 267.7 | 1 | – | – | – |
| **Ours** | 3 | 495.4 | 96.8 % | 316.5 | 1 | – | – | – |
| OFTDA, d = 0 | 1 | 181.9 | 35.5 % | 3.0 | 0.515 | 171.0 | 48.5 % | 0.0 |
| OFTDA, d = 0 | 2 | 184.5 | 36.0 % | 5.6 | 0.413 | 262.2 | 58.7 % | 0.0 |
| OFTDA, d = 0 | 3 | 185.4 | 36.2 % | 6.5 | 0.374 | 310.0 | 62.6 % | 0.0 |
| OFTDA, d = 1 m/s | 1 | 382.6 | 74.7 % | 203.6 | 0.829 | 19.7 | 5.6 % | 49.3 |
| OFTDA, d = 1 m/s | 2 | 258.4 | 50.5 % | 79.5 | 0.578 | 188.3 | 42.2 % | 0.0 |
| OFTDA, d = 1 m/s | 3 | 247.1 | 48.3 % | 68.1 | 0.499 | 248.4 | 50.1 % | 0.0 |

d = 0 is OFTDA's model alone. d = 1 m/s is the top of OCR's network input range, where OCR's disturbance
estimator saturated in our AirStack flights.

![BRT volume against speed](volumes.png)

## Compute

| Method | Grid | Solve time | Device |
|---|---|---|---|
| **Ours** | 41³ × 11³ × 3 = 275M nodes (p, u, ζ) | 306 s + 0.6 s braking floor, **one solve for every velocity** | OSMO cluster GPU |
| OFTDA, d = 0 | 41³ × 60 = 4.1M nodes (p, θ) | 3.2, 2.9, 3.3 s, one solve per v_max | RTX 5090 |
| OFTDA, d = 1 m/s | same | 2.9, 3.3, 3.8 s, one solve per v_max | RTX 5090 |

Both use hj_reachability with WENO3 and third-order RK. Our solve needs about 31 GiB of GPU memory, more than the
RTX 5090 had free with Isaac Sim running, so it was not re-timed here.

## Stop check: does stopping from a "safe" position collide?

From every position outside the failure set (0.1 m grid), the drone flies level at v along +x and then stops.
It is flown for 3 s on PixelHJ's numpy model of the AirStack drone (PixelHJ `dev` `413702e`,
`utils/governed/flight/px4.py`, `configs/latest.yaml`: PX4 cascade, gains fitted to AirStack flight logs). A rollout collides when the 0.1 m body touches the true room. This check uses neither value function.

- *Setpoint to 0*: the velocity setpoint drops to 0, as OCR commands PX4 and as OFTDA's model assumes.
- *Brake*: our governed reference brakes at 6 m/s² and PX4 tracks it.

| v (m/s) | Stop | Ours safe: collide | OFTDA (d = 0) safe: collide | OFTDA safe, ours unsafe: collide |
|---|---|---|---|---|
| 1 | setpoint to 0 | **0 % (0 / 160 915)** | 4.2 % (14 255 / 340 971) | 7.9 % (14 255 / 180 056) |
| 1 | brake | **0 % (0 / 160 915)** | 0.4 % (1 353 / 340 971) | 0.8 % (1 353 / 180 056) |
| 2 | setpoint to 0 | **0 % (0 / 67 046)** | 15.4 % (52 542 / 340 228) | 19.2 % (52 542 / 273 182) |
| 2 | brake | **0 % (0 / 67 046)** | 10.1 % (34 510 / 340 228) | 12.6 % (34 510 / 273 182) |
| 3 | setpoint to 0 | **0 % (0 / 16 983)** | 26.5 % (89 749 / 338 808) | 27.9 % (89 749 / 321 825) |
| 3 | brake | **0 % (0 / 16 983)** | 23.1 % (78 290 / 338 808) | 24.3 % (78 290 / 321 825) |

Every collision among OFTDA's safe positions falls where ours is unsafe: the collision counts in the last two
columns are the same. The check flies one stop, not the best one, so a collision-free rollout doesn't prove a
position safe. A collision does show that the stop OFTDA assumes is not available.

## Figures

**Slices at z = 2 m** ([slices_z2.png](slices_z2.png); z = 4 m: [slices_z4.png](slices_z4.png)). Red is the BRT,
dashed blue is ours' BRT boundary.

![BRT slices at z = 2 m](slices_z2.png)

- **Ours.** The BRT grows ahead of each obstacle in the direction of travel, and along the side and rear walls
  too. Any change of velocity grows the tube by up to about 0.44 m per m/s, so the drone needs that clearance
  wherever it brakes, not only from the obstacle it is flying toward.
- **OFTDA, d = 0.** Its boundary is the failure set at every speed.
- **OFTDA, d = 1 m/s.** At 1 m/s it thickens on every side, including the +x wall the drone is not approaching.
  At 2 and 3 m/s only the +x wall and the obstacles stay thick.

**3D safe sets** (green is the safe set, grey the obstacles; each view cuts away a box to show the inside):
[iso](render_iso.png), [top](render_top.png), [front](render_front.png), [side](render_side.png).

![Safe sets, iso view](render_iso.png)

Rows: ours, OFTDA d = 0, OFTDA d = 1 m/s; columns: 1, 2, 3 m/s. The safe share is printed on each panel.

## Caveats

- **OFTDA here is the exact grid solve of OCR's model, not OCR's value network.** The network is trained to
  approximate this solve from a lidar scan, so this is OFTDA's best case. Its Dubins model is lifted to 3D with a
  vertical speed control in [−v_max, v_max] and a vertical disturbance bound equal to the horizontal one. The
  turn-rate disturbance is 0, and the horizon is ours (4 s, not OCR's 2 s; a longer horizon can only enlarge
  OFTDA's BRT).
- **One room.** Our BRT fills all three validation rooms at 4 m/s, so 4 m/s is not shown. Room 182 is the least
  dense; room 55 is 96 % unsafe at 2 m/s.
- **One slice of a 7D set.** Ours is shown at ζ = 0.03 m and velocity along +x only.
- **Solve times were measured on different hardware** (see Compute).

## Files

- [table.md](table.md): the volume and compute tables as generated.
- [metrics.json](metrics.json): every slice metric.
- [stop_check.md](stop_check.md), [stop_check.json](stop_check.json): the stop check.
- The OFTDA grids (`results/brt/oftda_room182/*.npz`, 42 MB) are not in git. Rebuild them with
  `brt/oftda_room.py` (about 20 s for all six).
