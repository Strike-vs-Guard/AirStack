# OCR baseline vs no filter in the PixelHJ validation rooms

First results for the OCR baseline (observation-conditioned reachability, Lin et al., arXiv:2412.09989) on the
AirStack Isaac Sim drone. It was flown in PixelHJ's validation rooms 39, 182 and 55, with the same pilot and no
filter as the control. The setup, the adaptations made to OCR and the commands to reproduce are in
[../../README.md](../../README.md). This page summarizes one flight per method per room (n = 1).

**Setup in brief.** Each room runs the same 49 s key script: PixelHJ's run6 without the vertical segments, capped at
2 m/s. The drone takes off to 2 m and then holds about 1.65 m. OCR uses the published pretrained network (planar
Dubins, trained on cylinders) behind a holonomic adapter. Its scan is the Ouster cloud cut to ±0.35 m around the
drone's height. "No filter" sends the pilot's velocity straight to PX4. Ground truth is the simulator's true pose
checked against the room geometry from PixelHJ.

## Headline

| Room | Method | Contacts (rotor disc) | Time in contact | Time < 0.35 m (sphere) | Below 0.5 m altitude | Filter active |
|---|---|---|---|---|---|---|
| 39 | **OCR** | 13 + floor | 17.5 s | 13.5 s | 7.8 s, ended on the floor | 63 % |
| 39 | no filter | 15 | 25.6 s | 20.7 s | 1.0 s, recovered | |
| 182 | **OCR** | 4 | 4.4 s | 6.1 s | never (min 1.21 m) | 42 % |
| 182 | no filter | 8 | 33.7 s | 32.4 s | 20.2 s, ended on the floor | |
| 55 | **OCR** | 7 | 14.5 s | 15.6 s | never (min 1.59 m) | 67 % |
| 55 | no filter | 25 + floor | 28.7 s | 25.9 s | 10.7 s, ended on the floor | |

*Contact (rotor disc)*: the drone is modeled as a flat disc of radius 0.35 m at its height (the sim Iris's rotor
hubs and body corners). A contact is any part of the disc coming within 0.10 m of an obstacle, wall, floor or
ceiling. The count is the number of separate touches. *Sphere*: the drone's centre is within 0.35 m of a surface.
This also counts flying over an obstacle with room to spare, so it overstates contact, and it is shown only for
comparison with the earlier report. *Filter active*: the share of 0.05 s control steps where OCR changed the
pilot's command. All flights last 54 s from the first control step.

**What the flights show**

1. **OCR cut contact time in every room, by a third in room 39, by half in room 55 and by seven times in
   room 182. It never reached zero.** It also kept the drone flying in rooms 182 and 55, where the unfiltered drone ended
   on the floor.
2. **Room 39 is OCR's worst flight, and PX4's state estimate failed in it.** At 40.2 s the drone brushed the
   thin pillar at (−2.8, −1.0). Over the next 1.4 s its true speed rose to 4 m/s, twice the pilot's cap, while
   odometry reported 0.9–1.9 m/s and OCR commanded as little as 0 m/s. It crossed the room and struck the pillar
   at (2.5, −3.3) at 41.8 s, then fell at 42.7 s and stayed on the floor. The unfiltered drone in the same room
   dipped below 0.5 m for 1 s and recovered. With n = 1, one estimator failure decides this outcome, and it needs
   repeat flights before it can count against OCR.
3. **OCR saw every obstacle it touched.** In all 24 of OCR's contacts with walls and obstacles, the obstacle
   crossed the scan's height band. In the second before each contact, OCR's value at the drone was already below
   0 and the filter was acting for 40–100 % of the steps. The drone did not follow the command: its measured
   velocity differed from the filtered command by 0.5–1.6 m/s. For example, in room 182 at 28.5 s the command was
   0.32 m/s while the drone was moving at 1.84 m/s. OCR's Dubins model can change speed instantly, and the PX4
   quadrotor cannot. The disturbance estimate meant to cover this sat at its 1 m/s cap for 46–50 % of the steps
   in rooms 39 and 182, the edge of what the network was trained on. This is the gap that retraining OCR on drone
   dynamics, the planned second tier, should close.
4. **Correction to the first report.** It blamed OCR's remaining contacts in rooms 182 and 55 on beams the
   height-limited scan could not see. The rotor-disc model and the band check do not support that:
   - In room 182 the "beam contacts" came from the sphere model. The drone was flying 0.29 m above a beam whose
     top is at 1.35 m, without touching it.
   - The beams OCR did touch in room 55 were inside the scan band.

## Room 39

![room 39 trajectories](room_39/trajectories.png)

![room 39 BRT snapshots](room_39/brt_snapshots.png)

![room 39 value vs ground truth](room_39/value_timeline.png)

Animation: [room_39/flight.gif](room_39/flight.gif)

- Both methods mostly touch walls and the thin pillar at (−2.8, −1.0); OCR touched that pillar (radius 0.16 m)
  five times. OCR also hits the pillar at (2.5, −3.3), and that strike knocks it to the floor. All of these are
  at hover height and inside the scan band.
- OCR's run ends with the drone on the floor along the y = −4 wall. The unfiltered drone stays airborne but
  keeps rubbing the x = −4 wall in the last 6 s.
- PX4's position estimate broke when OCR brushed the thin pillar at (−2.8, −1.0) at 40.2 s. From then on:
  - odometry was up to 3 m off the true position (median error 0.06 m before);
  - it underreported the speed: the drone reached 4 m/s while odometry showed 0.9–1.9 m/s. This is the long
    straight blue segment towards (2.5, −3.3) in the top view;
  - yaw stayed within 5° of the truth until the fall.

  OCR's inputs are relative to the drone, so the scan it acted on stayed correct, and the figures place the BRT
  at the true pose. But PX4 tracked OCR's velocity commands against its broken velocity estimate, so the
  commands had little effect, and the drone hit the far pillar at 41.8 s.

## Room 182

![room 182 trajectories](room_182/trajectories.png)

![room 182 BRT snapshots](room_182/brt_snapshots.png)

![room 182 value vs ground truth](room_182/value_timeline.png)

Animation: [room_182/flight.gif](room_182/flight.gif)

- The unfiltered drone pinned itself into the x = −4 wall near (−3.7, 3.9) at 32 s and stayed down for the
  remaining 22 s.
- OCR touched only the walls at x = ±4 and the sphere at (−2.3, −3.9), twice. The long beams at x ≈ 0.2 and
  x ≈ 1.4 in the plot sit below or above the hover height (light grey). The low one shows up in OCR's scan as a
  wall, which is part of why OCR filters so often around x ≈ 0.

## Room 55

![room 55 trajectories](room_55/trajectories.png)

![room 55 BRT snapshots](room_55/brt_snapshots.png)

![room 55 value vs ground truth](room_55/value_timeline.png)

Animation: [room_55/flight.gif](room_55/flight.gif)

- Five of OCR's seven contacts are with two beams that run along x:
  - the beam at y = 1.9 (axis at z 1.58, radius 0.18; three touches), which crosses the hover height;
  - the beam at y = −1.91 (axis at z 1.93, radius 0.13; two touches), whose underside at z 1.80 was 0.04 m
    above the drone's centre.

  Both were in the scan band, and OCR was inside its BRT and filtering each time; the drone overshot.
- The unfiltered drone hit the floor at 17 s and again at 34 s, recovering both times. From 41 s it scraped down
  the x = 4 wall, and it stayed on the floor from about 46 s.

## Reading the figures

- **Trajectories**: the simulator's true pose seen from above.
  - Blue (solid) is OCR and orange (dashed) is no filter. Both get the same keys at the same times.
  - Dark grey obstacles cross the hover height; light grey ones are at other heights (all obstacles projected).
  - × marks the start of each rotor-disc contact and ▼ the first drop below 0.5 m.
  - The keys are open loop, so the two paths stop being comparable once either drone has been knocked off course.
- **Estimated BRT**: OCR's own estimate of the backward reachable tube at a moment of the flight. Its value
  network gets that step's 100-ray scan and disturbance bounds and is evaluated on a 0.1 m grid around the
  drone. The plot is the slice at the current heading φ (the arrow), with the filter's calibration adjustment of
  −0.5 applied.
  - The shaded area is V ≤ 0: positions from which, heading φ, OCR expects a collision within its 2 s horizon
    whatever it does.
  - The dotted line is V = 0.35, where the filter starts to act.
  - The dots are the scan returns the network saw.
  - Snapshots are spread over the flight, each moved to the lowest-value step within ±1 s, so they show the filter
    at work rather than in open space.
  - The grid and the scan are drawn at the true pose. OCR's inputs are relative to the drone, and its heading
    is in the odometry frame, whose yaw matched the truth to a few degrees. Measured from odometry, the scan's
    error against the true room is 0.07–0.10 m.
  - This is the network's estimate, not the true BRT. Behind and beyond the nearest obstacle it has little
    information, and its shape there is not meaningful.
- **Value vs ground truth**: top, OCR's value at the drone's own state, shaded where the filter acted; bottom, the
  true gap between the rotor disc and the nearest surface for both flights.
- **Animation**: the same view as the snapshots, one frame every 0.25 s of sim time, at 12 frames/s (3× real
  time). The obstacles are cut at the drone's current height. The orange dot and dash are the unfiltered drone at
  the same moment.

## Caveats

- One flight per method per room. Contact counts in particular swing a lot with a single strike or fall.
- PixelHJ itself has not been flown with this pilot yet, so this page compares OCR only with flying unfiltered.
  The guide's section on PixelHJ flights has the command.
- The body model is an estimate: a 0.35 m disc with a ±0.10 m half-thickness. The table also gives the sphere
  numbers. At PixelHJ's agent radius of 0.1 m, OCR still reaches negative clearance in rooms 39 and 55 (−0.047 m
  and −0.043 m) but not in room 182 (+0.119 m).
- PX4's estimator can fail after a collision (room 39 at 40.2 s). Metrics after a vehicle's first hard strike
  say more about PX4 than about the filter.
- OCR runs on its published quadruped network: planar Dubins, 2 s horizon, cylinders, a 2 m/s speed limit. These
  flights test transfer, not OCR at its best.

## Reproduce

```bash
# flights (Isaac Sim stack, about 4 min each); see ../../README.md for setup and the network download
bash baselines/fly_rooms.sh ocr 1        # -> baselines/results/ocr_{39,182,55}_1
bash baselines/fly_rooms.sh none 1       # -> baselines/results/ctrl_{39,182,55}_1
# metrics table per room
python3 baselines/compare_flights.py --room 182 baselines/results/ocr_182_1 baselines/results/ctrl_182_1
# this page's figures and animations (host, needs PixelHJ and torch; about 2 min per room with the GIF)
for R in 39 182 55; do
  python3 baselines/plot_flights.py --room $R --ocr baselines/results/ocr_${R}_1 \
      --ctrl baselines/results/ctrl_${R}_1 --out baselines/results/summary/room_$R
done
```

Each `room_*/metrics.json` holds the full metrics and a list of every contact. Each contact has its time,
duration, gap, height, the kind of surface touched, whether that surface was in the scan band, the keys pressed
and whether OCR was filtering.
