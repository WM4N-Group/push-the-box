"""Markerless RGB-D push experiment. --viewer uses mjpython on macOS."""
import argparse
import json
from pathlib import Path
import queue
import time
import cv2
import mujoco
import numpy as np
from rgbd_camera import load_config, save_frame, MujocoRGBD, SimOdometry
from box_perception import BoxPerception
from mujoco_push_scene import Scene, ROOT
from visual_push_controller import VisualPushController
from vision_evaluation import VisionEvaluation


def prepare_frame_dir(report_path):
    """Preserve earlier captures without mixing phases from different runs."""
    out = report_path.parent / (report_path.stem + '_frames')
    if out.exists():
        out.rename(out.with_name(out.name + '_archive_' + str(time.time_ns())))
    out.mkdir(parents=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera-config',type=Path,default=ROOT/'camera/config/d435i_sim.json')
    p.add_argument('--probe',action='store_true')
    p.add_argument('--validate-camera',action='store_true',help='Check rendered depth against configured/asymmetric intrinsics')
    p.add_argument('--replay-frame',type=Path,help='Run the same perception on a recorded simulated/real RGB-D frame')
    p.add_argument('--viewer',action='store_true')
    p.add_argument('--autostart',action='store_true')
    p.add_argument('--box-y',type=float,default=0.)
    p.add_argument('--box-yaw',type=float,default=0.,help='Degrees; scene initialization only')
    p.add_argument('--box-distance',type=float,default=1.)
    p.add_argument('--box-mass',type=float,default=1.)
    p.add_argument('--distance',type=float,default=.5)
    p.add_argument('--speed',type=float,default=.10)
    p.add_argument('--seconds',type=float,default=81.)
    p.add_argument('--seed',type=int,default=None)
    p.add_argument('--blackout',type=float,nargs=2,action='append',default=[],metavar=('START','END'))
    p.add_argument('--report',type=Path,default=ROOT/'runtime/reports/vision_push.json')
    args=p.parse_args()
    if not np.isfinite([args.box_y,args.box_yaw,args.box_distance,args.box_mass,args.distance,args.speed,args.seconds]).all():p.error('Arguments must be finite')
    if args.box_distance<.8 or args.box_mass<=0 or not .05<=args.distance<=1.5 or not .03<=args.speed<=.2 or args.seconds<=0:p.error('Invalid scenario limits')
    if any(not np.isfinite([a,b]).all() or a<0 or b<=a for a,b in args.blackout):p.error('Invalid blackout interval')
    cfg=load_config(args.camera_config)
    if args.replay_frame:
        from rgbd_camera import load_frame
        frame=load_frame(args.replay_frame);vision=BoxPerception(cfg);obs=vision.estimate(frame)
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(dict(reliable=obs.reliable,reason=obs.reason,confidence=obs.confidence,
            front_base=obs.in_base(frame.pose)),indent=2)+'\n')
        cv2.imwrite(str(args.report.with_suffix('.png')),vision.diagnostic(frame,obs))
        print(args.report.read_text())
        return 0 if obs.reliable else 1
    if args.validate_camera:
        from rgbd_validation import validate_projection
        print(json.dumps(validate_projection(cfg),indent=2))
        return 0
    if args.seed is not None:cfg['seed']=args.seed
    scene=Scene(camera_config=cfg,box_distance=args.box_distance,box_mass=args.box_mass,box_y=args.box_y,box_yaw=np.deg2rad(args.box_yaw))
    controller=VisualPushController(scene,args.distance,args.speed)
    cam=MujocoRGBD(scene.model,cfg)
    odom=SimOdometry(cfg);vision=BoxPerception(cfg);evaluation=VisionEvaluation(scene)
    cam.blackouts=args.blackout
    out=prepare_frame_dir(args.report)
    events=queue.SimpleQueue();window=None
    if args.viewer:
        from mujoco import viewer
        window=viewer.launch_passive(scene.model,scene.data,key_callback=events.put)
        window.cam.lookat[:]=[.65,0,.3];window.cam.distance=2.8;window.cam.azimuth=110;window.cam.elevation=-22
        window.opt.geomgroup[3]=0
        print('SPACE/ENTER: start/pause; R: restart; close window: exit',flush=True)
    paused=args.viewer and not args.autostart
    next_camera=0.;next_perception=0.;frame=None;obs=None
    seen_states=set();last_log=-1.;written=False
    stats={'frames':0,'reliable_frames':0,'reasons':{},'blackouts':args.blackout}
    wall_start=time.monotonic()

    def save():
        report=controller.report();report['evaluation_only']=evaluation.report(controller.push_direction,args.distance)
        report['camera_config']=cfg;report['perception']=stats
        report['wall_seconds']=time.monotonic()-wall_start
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        with args.report.with_suffix('.jsonl').open('w') as f:
            for row in controller.rows:f.write(json.dumps(row)+'\n')
        if frame is not None:
            cv2.imwrite(str(out/'latest_perception.png'),vision.diagnostic(frame,obs))
        print(json.dumps({key:report[key] for key in ('passed','state','failure','odom_push_stroke_m','pause_count','evaluation_only','perception','wall_seconds')},indent=2),flush=True)
        return report

    try:
        while window is None or window.is_running():
            tick=time.monotonic()
            while not events.empty():
                key=events.get_nowait()
                if key in (82,114):
                    out=prepare_frame_dir(args.report)
                    controller.reset();odom.reset();cam.reset();cam.blackouts=args.blackout
                    vision=BoxPerception(cfg);evaluation=VisionEvaluation(scene)
                    next_camera=next_perception=0.;frame=obs=None;seen_states=set();written=False;paused=False;last_log=-1
                    stats={'frames':0,'reliable_frames':0,'reasons':{},'blackouts':args.blackout}
                    wall_start=time.monotonic()
                elif key in (32,257):paused=not paused if key==32 else False
            t=float(scene.data.time)
            pose=odom.update(t,scene.data.xmat[controller.base_id].reshape(3,3),scene.data.qvel[:3])
            if not paused and controller.state not in ('DONE','FAILED'):
                use_camera=controller.needs_vision
                if use_camera and t+1e-8>=next_camera:
                    frame=cam.read(scene.data,pose)
                    next_camera+=1./cfg['fps']
                if use_camera and frame is not None and t+1e-8>=next_perception:
                    obs=vision.estimate(frame)
                    next_perception+=1./cfg['perception_hz']
                    stats['frames']+=1;stats['reliable_frames']+=int(obs.reliable)
                    stats['reasons'][obs.reason]=stats['reasons'].get(obs.reason,0)+1
                    if controller.state not in seen_states:
                        cv2.imwrite(str(out/f'{t:06.2f}_{controller.state}.png'),vision.diagnostic(frame,obs))
                        save_frame(frame,out/f'{t:06.2f}_{controller.state}.npz')
                        seen_states.add(controller.state)
                    if args.probe:
                        save_frame(frame,out/'frame.npz')
                        print(obs,flush=True)
                        return 0 if obs.reliable else 1
                # Physical evaluation can observe every control tick, never affects commands.
                sample=obs if use_camera else None
                evaluation.update(sample if sample and abs(t-sample.timestamp)<1e-8 else None,pose)
                controller.step(sample,pose)
                if t>=args.seconds and controller.state not in ('DONE','FAILED'):controller.fail('run_duration_exceeded')
                if int(t//2)!=last_log:
                    last_log=int(t//2)
                    print(f'{t:.1f}s {controller.state}: odom stroke={controller.progress:.3f}m vision={sample.reason if sample else "off"}',flush=True)
            if controller.state in ('DONE','FAILED') and not written:
                report=save();written=True
                if window is None:return 0 if report['passed'] and report['evaluation_only']['physical_success'] else 1
            if window:
                # Tracking view follows robot odometry only, not box simulation pose.
                with window.lock():
                    window.cam.lookat[0]=pose.T_world_base[0,3]+.55
                    label=window.user_scn.geoms[0]
                    mujoco.mjv_initGeom(label,mujoco.mjtGeom.mjGEOM_LABEL,np.zeros(3),
                        np.array([window.cam.lookat[0],0,1.05]),np.eye(3).reshape(-1),np.ones(4))
                    label.label=f'{"READY / PAUSED" if paused else controller.state} | odom stroke {controller.progress:.2f}/{args.distance:.2f} m | R: restart'
                    window.user_scn.ngeom=1
                window.sync()
                time.sleep(max(0.,.02-(time.monotonic()-tick)))
        if not written:save()
    finally:
        cam.close()
        if window:window.close()
    return 0

if __name__=='__main__':raise SystemExit(main())
