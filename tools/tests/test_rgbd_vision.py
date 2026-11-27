"""Image-only perception, transform/unit contracts, and pause behaviour tests."""
import copy
import json
from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np
import mujoco

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rgbd_camera import (load_config, mount_transform, Intrinsics, PoseEstimate,
                         frame_from_registered, register_depth, SimOdometry, rpy_rotation, save_frame, load_frame)
from box_perception import BoxPerception
from mujoco_push_scene import Scene, ROOT
from visual_push_controller import VisualPushController


def synthetic_frame(cfg, timestamp=0., all_missing=False):
    k=Intrinsics.from_dict(cfg['color'])
    T=mount_transform(cfg)
    pose=PoseEstimate(timestamp,np.eye(4),.001)
    pose.T_world_base[2,3]=.32
    Twc=pose.T_world_base@T
    v,u=np.indices((k.height,k.width))
    rays=np.stack(((u-k.cx)/k.fx,(v-k.cy)/k.fy,np.ones_like(u)),axis=-1)@Twc[:3,:3].T
    z=(1.-Twc[0,3])/rays[:,:,0]
    world=rays*z[:,:,None]+Twc[:3,3]
    mask=(abs(world[:,:,1])<.2)&(world[:,:,2]>.02)&(world[:,:,2]<.4)&(z>0)
    rgb=np.full((k.height,k.width,3),50,np.uint8)
    rgb[mask]=[225,120,40]
    rng=np.random.default_rng(4)
    depth=z+rng.normal(0,.0015,z.shape)
    depth[~mask|(rng.random(z.shape)<.2)]=np.nan
    if all_missing:depth[:]=np.nan
    return frame_from_registered(rgb,depth,k,T,pose,timestamp,timestamp)


class RGBDTests(unittest.TestCase):
    def setUp(self):self.cfg=load_config(ROOT/'camera/config/d435i_sim.json')

    def test_metric_depth_alignment_and_missing_values(self):
        k=Intrinsics(32,24,25,25,15.5,11.5,'color')
        z=np.full((24,32),1.2,np.float32);z[4,7]=np.nan
        np.testing.assert_allclose(register_depth(z,k,k,np.eye(4)),z,equal_nan=True,atol=1e-6)
        raw=np.full((24,32),1200,np.uint16);raw[4,7]=0
        pose=PoseEstimate(1.,np.eye(4),.01)
        frame=frame_from_registered(np.zeros((24,32,3),np.uint8),raw,k,np.eye(4),pose,1.,1.,depth_unit_m=.001)
        self.assertAlmostEqual(float(frame.depth_m[0,0]),1.2,places=5)
        self.assertTrue(np.isnan(frame.depth_m[4,7]))
        with self.assertRaisesRegex(ValueError,'Unsynchronised'):
            frame_from_registered(frame.rgb,raw,k,np.eye(4),pose,1.,.9,depth_unit_m=.001)

    def test_depth_to_color_translation(self):
        k=Intrinsics(32,24,20,20,15.5,11.5,'color')
        depth=np.full((24,32),np.nan);depth[12,16]=1.
        T=np.eye(4);T[0,3]=.1
        registered=register_depth(depth,k,k,T)
        self.assertAlmostEqual(float(registered[12,18]),1.)
        self.assertEqual(np.isfinite(registered).sum(),1)

    def test_noisy_markerless_plane_and_region(self):
        f=synthetic_frame(self.cfg)
        obs=BoxPerception(self.cfg).estimate(f)
        self.assertTrue(obs.reliable,obs.reason)
        self.assertLess(abs(obs.center_world[0]-1),.003)
        self.assertLess(abs(obs.center_world[1]),.015)
        self.assertGreater(obs.normal_world[0],.999)
        self.assertTrue(np.all(abs(obs.region_world[:,1])<.2))
        self.assertGreater(obs.width_m,.3)
        self.assertLess(obs.rms_m,.003)

    def test_missing_depth_and_wrong_appearance_rejected(self):
        v=BoxPerception(self.cfg)
        self.assertEqual(v.estimate(synthetic_frame(self.cfg,all_missing=True)).reason,'insufficient_depth')
        f=synthetic_frame(self.cfg);f.rgb[:]=100
        self.assertEqual(v.estimate(f).reason,'box_not_segmented')

    def test_odometry_integrates_velocity_without_translation_input(self):
        od=SimOdometry(self.cfg)
        for i in range(1,101):pose=od.update(i*.02,np.eye(3),np.array([.1,0,0]))
        self.assertLess(abs(pose.T_world_base[0,3]-.2),.005)
        self.assertGreater(pose.position_std_m,.001)

    def test_stale_vision_stops_commands_but_steps_physics_and_recovers(self):
        scene=Scene();controller=VisualPushController(scene)
        f=synthetic_frame(self.cfg);obs=BoxPerception(self.cfg).estimate(f)
        controller.state='ALIGN';controller.command[:]=[.1,.05,.02]
        scene.data.time=.5
        pose=PoseEstimate(.5,np.eye(4),.001)
        pose.T_world_base[2,3]=.32
        controller.step(obs,pose)
        self.assertEqual(controller.state,'PAUSED_VISION')
        np.testing.assert_array_equal(controller.command,0)
        self.assertGreater(scene.data.time,.5)
        for _ in range(3):
            f=synthetic_frame(self.cfg,scene.data.time);obs=BoxPerception(self.cfg).estimate(f)
            controller.step(obs,f.pose)
        self.assertEqual(controller.state,'ALIGN')

    def test_push_without_camera_counts_only_travel_after_clearance(self):
        scene=Scene();controller=VisualPushController(scene)
        controller.state='PUSH'
        controller.push_direction=np.array([1.,0.,0.])
        controller.push_start=np.array([0.,0.,.32])
        controller.clearance=.15
        for x,expected in [(.10,'PUSH'),(.64,'PUSH'),(.66,'STOP')]:
            pose=PoseEstimate(scene.data.time,np.eye(4),.001)
            pose.T_world_base[:3,3]=[x,0.,.32]
            self.assertFalse(controller.needs_vision)
            controller.step(None,pose)
            self.assertEqual(controller.state,expected)
            self.assertAlmostEqual(controller.progress,max(0.,x-.15))
        controller.elapsed=2.
        pose.timestamp=scene.data.time
        controller.step(None,pose)
        self.assertEqual(controller.state,'DONE')

    def test_record_replay_retains_metric_frame_contract(self):
        frame=synthetic_frame(self.cfg,1.2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'frame.npz';save_frame(frame,path);restored=load_frame(path)
        np.testing.assert_array_equal(frame.rgb,restored.rgb)
        np.testing.assert_allclose(frame.depth_m,restored.depth_m,equal_nan=True)
        self.assertEqual(frame.intrinsics,restored.intrinsics)
        self.assertEqual(frame.timestamp,restored.timestamp)
        self.assertTrue(BoxPerception(self.cfg).estimate(restored).reliable)

    def test_high_level_control_independent_of_hidden_box_pose(self):
        # Identical robot state and camera observation, different hidden box states.
        a,b=Scene(),Scene()
        ca,cb=VisualPushController(a),VisualPushController(b)
        b.data.qpos[b.box_q:b.box_q+3]=[3.,2.,.8]
        mujoco.mj_forward(b.model,b.data)
        ca.state=cb.state='ALIGN'
        f=synthetic_frame(self.cfg);obs=BoxPerception(self.cfg).estimate(f)
        ca.step(obs,f.pose);cb.step(obs,f.pose)
        np.testing.assert_array_equal(ca.command,cb.command)
        np.testing.assert_array_equal(ca.policy.previous,cb.policy.previous)
        np.testing.assert_allclose(a.data.ctrl,b.data.ctrl,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(ca.arm_target,cb.arm_target)

if __name__=='__main__':unittest.main()
