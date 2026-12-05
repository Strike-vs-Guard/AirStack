Paper Narrative

* Intro  
  * Introduce the MAV safe agile flight setting. Explain why honing in on this specific problem has implications to the robotics community as a whole  
    * solving safe agile flight with this approach will enable high dimensional safety in general, e.g. possibly can generalize to high-D humanoids in cluttered environments, thus resulting in more widespread policy deployment, and safer human teleop demonstration data collection  
  * State the key flavor of our paper. Our paper is about making SAFE filters work for REAL WORLD CHALLENGES. In particular, we look at these challenges:  
    * scaling up the state and control space to MAVs  
      * in the real world, there are variable velocities that really change the safety of the drone \-\> variable velocities introduce variable control lag → ideally we could include this all in the state space BUT solving HJ numerically is memory capped at around 7 dimensions → how do we capture the full 16-D state space when we’re capped at 7 dimensions?  
    * overcoming limited FOV and partial observability online  
      * harder to infer the full value map from a single sensor observation, memory is needed  
      * Using memoryless FOV is likely too conservative (you want to be able to fly in space you just saw)  
    * sources of error, including state estimation and depth perception  
      * how do we manage error without sacrificing agility from being overconservative?  
  * We hypothesize to address them with these approaches  
    * governed reference, the tube becomes a state variable, linear approximation, the resulting grid is 7D  
    * incremental mapping, warm starting  
    * something something CVaR based on state estimation and perceptual covariances  
  * Should our hypotheses prevail, the community will have a new real world safety guaranteed agile flight approach. PREDICTED OUTCOMES  
    * the drone will not crash even with limited FOV  
    * outcomes for planning: reliable least-restrictive unsafe set allows more efficient and agile planning. We will run experiments to show this  
    * as a filter: safe teleop enables more acrobatic trajectories for future expert imitation learning, resulting in agile policies  
  * Should our hypothesis fail, we will still learn from the investigations as follows  
    * a  
    * b  
    * c  
* Select Related Work and Pwning Them  
  * OFTDA  
    * they have fixed velocities only and assume instantaneous velocity  
  * DeepReach   
    * weak to specific obstacle geometries, takes forever to converge  
  * Governed Reference and lyapanuv safety filter as motivation for our approach  
* Problem Formulation  
  * FULL MAV state and control dynamics. This is really important to show the full complexity of the state and why the problem is challenging  
  * The partial observation of the world  
  * task: minimize time to goal subject satisfying all collision constraints, under some acceptable risk threshold  
  * Assumptions  
    * Static environment  
* Proposed Methods  
  * Governed Reference  
    * MOTIVATION: due to the challenge of , we propose to encapsulate the state as a governed reference controller, inspired from \[WHAT SOURCE\]  
  * Incremental Mapping  
    * MOTIVATION: due to the challenge of complex obstacles in higher-D causing more obstructions, we use evidence grids  
  * Managing Sources of Error with CVaR  
    * MOTIVATION: due to the challenge of noise in the state estimation and depth estimation impacting mapping, we propose to use CVaR   
* Preliminary Experiments, Results and takeaways  
  * General Environmental Setup  
    * We use AirStack and Isaac Sim, which is fantastic btw  
    * specify that this uses actual PX4 SITL and realistic dynamics via Pegasus sim  
    * camera based depth sensing  
    * we currently use ground truth odometry and depth  
  * Effect of Governed Reference on MAV with realistic dynamics  
    * EXPERIMENT: vs OFTDA vs DeepReach BRTs  
      * Setup  
        * one static room of complex cluttered obstacles. solve it on our governed reference state vs OFTDA vs DeepReach, on varying velocities and show the BRT. Show 3 velocities per approach  
      * Results  
        * qualitative visual from many angles  
        * quantitative  
          * volume size  
          * calculation/solve time  
      * Reader Takeaways  
        * the BRT of DeepReach should be way too coarse and inaccurate at high-D  
        * the BRT from OFTDA should be way too small(?). also changing the velocity does not change the BRT size  
    * EXPERIMENT: we compare our governed reference safety filter vs OFTDA’s safety filter effectiveness on shielding policies, and measure reach and collision rate (DONE, ANDREW)  
      * Setup  
        * here we augment OFTDA to work in 3D. OFTDA is fixed velocity and suffers from not capturing the disturbance properly  
      * Results  
        * we show that OFTDA is ineffective as a safety filter and still collides, whereas our approach never collides across hella trials  
        * qualitative  
          * plotted trajectories  
          * Commanded vs true velocity (graph) (really just filtered velocity)  
          * Commanded vs filtered acceleration (x,y,z) possibly?  
        * quantitative  
          * reach rate  
          * collide rate  
          * velocity mean  
          * velocity stdev (to show variable velocity)  
      * Reader Takeaways  
        * reader understands that velocity and control lag actually matters a lot for safety and that assuming it into the disturbance is invalid  
  * Incremental Mapping  
    * here we show the effect of single-observation vs solving from incremental mapping  
    * EXPERIMENT: same network: current FOV-only (memoryless) vs incremental map vs fully observed map  
      * Setup  
        * Assume a small tunnel from start of drone to frustum is free space using 0.35m radius  
        * Require commanded velocity to within FOV (vf and vz within frustum, vl \= 0\)  
        * Give both FOV only and accumulating drones random commands:  
          * Evaluate conservativeness of FOV only vs accumulating vs fully observed  
            * Expected outcome: accumulating drone is allowed to escape into already observed space  
          * Maybe compare coverage, avg speed, etc?  
      * Results  
        * Qualitative  
          * Could show value over time..would require a long flight to show affect of accumulating possibly  
        * Quantitative  
          * mean, min, max value  
          * mean, min, max filter effect (cmd acceleration \- filtered, desired velo \- true)  
      * Reader Takeaways  
        * reader understands that memory is important for least restrictive navigation  
        * Ya we want to show the benefit in escaping without simply slowing down that u get from accumulating vs FOV only, which should be apparent by the mean, min, max filter effect  
* Future Experiments  
  * To validate core hypotheses  
    * Governed Reference  
      * what is the loss from the linear approximation? how do we mitigate it (possibly with the CVaR?)  
    * Incremental mapping  
      * Egocentric crop for robustness in larger environments – real-time computational concerns  
      * reduce memory bottleneck: warm starting, partial solves on visible area only  
      * Learning incremental value updates?  
    * Managing Sources of Error with CVaR  
      * State estimation and Depth Perception error  
    * Real world deployment on ModalAI drones in the lab  
  * To validate hypotheses on beneficial outcomes  
    * Implement a search planner similar to DualGuardMPPI but works online  
    * Use the safe filter to safely collect agile teleop demonstration data in the real world that we then fit a policy to mimic, show that because of our safe filter we can collect expert data very easily  
* Conclusion  
  * we propose to address real world challenges that are still blocking deploying HJ reachability on real world high dimensional robot dynamical systems. the study and outcomes would have large impacts on the robotics community

