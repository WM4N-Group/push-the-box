"""Renderer calibration validation with deliberately asymmetric camera intrinsics."""
import copy
import numpy as np
from rgbd_camera import MujocoRGBD, SimOdometry, PoseEstimate, rpy_rotation
from box_perception import BoxPerception
from mujoco_push_scene import Scene


def validate_projection(config):
    results=[]
    for name in ('configured','off_center_non_square_pixels'):
        cfg=copy.deepcopy(config)
        if name!='configured':
            cfg['color'].update(fx=492.,fy=438.,cx=343.,cy=219.)
            cfg['depth'].update(fx=397.,fy=376.,cx=302.,cy=250.)
        cfg['depth_model'].update(sigma0_m=0.,sigma_z2=0.,dropout=0.,edge_dropout=0.,frame_dropout=0.)
        scene=Scene(camera_config=cfg,box_y=.04,box_yaw=np.deg2rad(8))
        assert scene.model.joint(0).qposadr[0]==0
        assert scene.model.jnt_bodyid[0]==scene.model.body('base').id
        camera=MujocoRGBD(scene.model,cfg)
        try:
            frame=camera.read(scene.data,SimOdometry(cfg).pose)
            obs=BoxPerception(cfg).estimate(frame)
            if not obs.reliable:raise AssertionError((name,obs.reason))
            box=scene.model.body('push_box').id
            R=scene.data.xmat[box].reshape(3,3)
            face=scene.data.xpos[box]-.2*R[:,0]
            error=abs(float(obs.normal_world@(obs.center_world-face)))
            angle=float(np.arccos(np.clip(obs.normal_world@R[:,0],-1,1)))
            assert error<.004,(name,'plane distance',error)
            assert angle<.01,(name,'plane normal',angle)
            results.append(dict(profile=name,plane_error_m=error,normal_error_rad=angle,passed=True))
        finally:camera.close()
    return results
