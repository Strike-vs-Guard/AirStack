Room volume 512 m^3; failure set (l < 0) 178.9 m^3 (35%). Slices: moving +x at v, zeta = 0.03 m.

| Method | v (m/s) | BRT (m^3) | BRT share | growth beyond failure set (m^3) | IoU with ours | ours' BRT it misses (m^3) | share of ours' BRT missed | unsafe beyond ours (m^3) |
|---|---|---|---|---|---|---|---|---|
| Ours | 1 | 352.9 | 68.9% | 174.0 | 1.000 | 0.0 | 0.0% | 0.0 |
| Ours | 2 | 446.7 | 87.2% | 267.7 | 1.000 | 0.0 | 0.0% | 0.0 |
| Ours | 3 | 495.4 | 96.8% | 316.5 | 1.000 | 0.0 | 0.0% | 0.0 |
| OFTDA d=0 | 1 | 181.9 | 35.5% | 3.0 | 0.515 | 171.0 | 48.5% | 0.0 |
| OFTDA d=0 | 2 | 184.5 | 36.0% | 5.6 | 0.413 | 262.2 | 58.7% | 0.0 |
| OFTDA d=0 | 3 | 185.4 | 36.2% | 6.5 | 0.374 | 310.0 | 62.6% | 0.0 |
| OFTDA d=1 | 1 | 382.6 | 74.7% | 203.6 | 0.829 | 19.7 | 5.6% | 49.3 |
| OFTDA d=1 | 2 | 258.4 | 50.5% | 79.5 | 0.578 | 188.3 | 42.2% | 0.0 |
| OFTDA d=1 | 3 | 247.1 | 48.3% | 68.1 | 0.499 | 248.4 | 50.1% | 0.0 |

| Method | compute |
|---|---|
| Ours | 306 s grid solve (41^3 x 11^3 x 3 = 275M nodes, 4 s horizon) + 0.6 s braking floor, one solve gives every velocity (OSMO cluster GPU) |
| OFTDA d=0 | per v_max: 3.2 s, 2.9 s, 3.3 s (41^3 x 60 = 4.1M nodes, RTX 5090); one solve per v_max |
| OFTDA d=1 | per v_max: 2.9 s, 3.3 s, 3.8 s (same grid) |
