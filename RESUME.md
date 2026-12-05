# Paused: Tesla-inspired upgrade (checkpoint 2026-12-05)

Live version (main branch, pushed): segmentation 88.2% mIoU, 278 FPS Core ML, steering correlation 0.32 / 0.58 / 0.06.
This branch (`wip/fsd-upgrade`, local only) holds the upgrade work in progress.

## Decisions already made by the user
- Build: **end-to-end planner** and **action-conditioned world model** (not the BEV occupancy head or Reality-View viewer for now).
- Data: about **3 hours of comma2k19** (~200 one-minute segments, ~7 GB as 160x120 frames at 10 fps).
- GPU budget: about **6 hours** of training, one job at a time; update the live demo at each step.

## Root cause of the weak steering (found, not yet fixed)
The global "2.8x depth scale correction" is wrong. Depth Anything is roughly right far away
(lane pixels at ~12.5 m, flat-ground geometry says ~13 m) but far too large near the hood at night,
so the road-plane fit says the camera is 3.4 m up. Rescaling all depth by ~0.33 then pulls the road
in to under 6.5 m, leaving nothing at the 20 m lookahead. Check: the diagnostic in the session
measured road points at 2.5-6.5 m forward after correction.

**Fix:** lift road and lane pixels with flat-ground geometry (inverse perspective mapping,
z = f * 1.22 / (v - v_horizon), horizon estimated per clip), and use learned depth only for
off-road objects. Then rerun `drive.py`, `render.py`, update README and the live viewer
(the "2.8x scale correction" stat must be rewritten: it describes the bug).

## Next steps, in order
1. IPM geometry fix in `scene3d.py` + test; rerun drive/render; push to main; update live page.
2. `python fetch_comma2k19.py --segments 200` (tested on 1 segment: 7 s, 600 frames, positions/orientations present).
3. Planner: frames (stack of 2-3) + speed -> future path (multi-hypothesis, ~33 points over 10 s) in the car frame,
   targets from ECEF `pos`/`ori` in log.npz. Hold out whole segments for validation.
4. World model: encode frames to latents, transformer predicts next latent given steering/speed;
   decode "dreams"; closed-loop test of the planner inside the world model.
5. Demo + README + portfolio card update; train MobileNet for the speed table if time allows.

## Public Tesla references used for inspiration
- Ashok Elluswamy, ICCV 2025 keynote "Building Foundational Models for Robotics at Tesla" (end-to-end net,
  queryable occupancy/objects for debugging, neural world simulator for closed-loop eval and RL), via press write-ups.
- FSD v15 (rolling out Nov-Dec 2026): shared vision encoder, diffusion-based "Reality View". Model sizes reported
  inconsistently (3B vs 10B); treat as unconfirmed.
