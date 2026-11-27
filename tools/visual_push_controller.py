"""Visual task controller. No box body/joint IDs, poses, sizes, or contacts.

Inputs: RGB-D-derived BoxObservation and time-aligned robot odometry.
Robot joint state and IMU/velocity feed the retained locomotion/IK modules.
"""
import numpy as np
import mujoco
from push_controller import HeightV5Policy, solve_ik


class VisualPushController:
    def __init__(self, scene, distance=.5, speed=.10):
        self.scene, self.distance, self.speed = scene, distance, speed
        self.policy=HeightV5Policy()
        self.base_id=scene.model.body('base').id
        self.tcp_id=scene.model.site('tcp').id
        self.reset()

    def reset(self):
        self.scene.reset();self.policy.reset()
        self.home=self.scene.data.qpos[self.scene.arm_q].copy()
        self.arm_target=self.home.copy();self.goal=None
        self.command=np.zeros(3)
        self.state='LOCATE';self.resume_state=None;self.failure=None
        self.transitions=[{'time':0.,'state':'LOCATE'}]
        self.elapsed=0.;self.stable=0.;self.lost_since=None;self.good_frames=0
        self.last_frame=-1.;self.arrival=None;self.push_direction=None
        self.push_start=None;self.travel=0.;self.clearance=0.
        self.progress=0.;self.pause_count=0
        self.max_arm_error=0.;self.arm_error_time=0.;self.max_tilt=0.
        self.ik_error=None;self.ik_target=None
        self.rows=[]

    def transition(self, state, reason=None):
        if state!=self.state:
            self.state=state;self.elapsed=0.;self.stable=0.
            self.transitions.append({'time':round(self.scene.data.time,3),'state':state,'reason':reason})
            print(f'[{self.scene.data.time:6.2f}s] {state}'+(f' ({reason})' if reason else ''),flush=True)

    def fail(self, reason):
        self.failure=reason;self.command[:]=0;self.transition('FAILED',reason)

    def _arm_plan(self, obs, pose):
        # Select a contact height inside the measured inset front region, within
        # the already validated arm working range. Lateral alignment precedes IK.
        T=pose.T_world_base
        region_base=(obs.region_world-T[:3,3])@T[:3,:3]
        low, high=np.min(region_base[:,2]), np.max(region_base[:,2])
        height=float(np.clip(.04,low+.01,high-.01))
        if low+.01>high-.01 or not .025<=height<=.065:
            self.fail('no_reachable_push_region');return
        self.ik_target=np.array([.63,0,height])
        try:self.goal,self.ik_error=solve_ik(self.scene,self.ik_target)
        except ValueError as exc:self.fail(str(exc));return
        delta=np.max(abs(self.goal-self.home))
        self.arm_duration=max(9.,1.875*delta/np.deg2rad(25),np.sqrt(5.774*delta/np.deg2rad(50)))
        self.transition('ARM_IK')

    @property
    def needs_vision(self):
        return self.state in ('LOCATE', 'ALIGN', 'PAUSED_VISION')

    def _approach(self, obs, pose, requested):
        t = self.scene.data.time
        T = pose.T_world_base
        center = T[:3,:3].T @ (obs.center_world - T[:3,3])
        normal = T[:3,:3].T @ obs.normal_world
        yaw = np.arctan2(normal[1], normal[0])
        if self.state == 'LOCATE':
            if t > 2 and self.good_frames >= 3:
                self.transition('ALIGN')
            return
        # Leave room to extend the .63 m TCP before touching the box.
        error = center[0] - .78
        in_position = abs(error) < .025 and abs(center[1]) < .025 and abs(yaw) < .04
        if not in_position:
            self.stable = 0.
            requested[1] = np.clip(1.3*center[1], -.10, .10)
            requested[2] = np.clip(1.5*yaw, -.30, .30)
            if abs(center[1]) < .08 and abs(yaw) < .15:
                requested[0] = np.clip(error, -.06, self.speed)
            return
        if np.max(abs(self.command)) > .005:
            self.stable = 0.
            return
        self.stable += .02
        if self.stable < .6 or self.good_frames < 3:
            return
        self._arm_plan(obs, pose)
        if self.state != 'ARM_IK':
            return
        self.push_direction = obs.normal_world.copy()
        self.push_direction[2] = 0.
        self.push_direction /= np.linalg.norm(self.push_direction)
        self.arrival = dict(time=float(t), frame_time=float(obs.timestamp),
                            front_in_base_m=center.tolist(), yaw_error_rad=float(yaw),
                            face_world_m=obs.center_world.tolist(),
                            normal_world=obs.normal_world.tolist())

    def step(self, observation, pose):
        if self.state in ('DONE','FAILED'):return
        s=self.scene;m,d=s.model,s.data;t=float(d.time)
        requested=np.zeros(3)
        odom_ok = pose.reliable and 0 <= t-pose.timestamp <= .05 and np.isfinite(pose.T_world_base).all()
        if self.needs_vision:
            fresh = (observation is not None and observation.reliable
                     and 0 <= t-observation.timestamp <= .25 and odom_ok)
            if not fresh:
                self.good_frames=0
                self.stable=0.
                self.command[:]=0
                if self.state not in ('LOCATE','PAUSED_VISION'):
                    self.resume_state=self.state
                    self.transition('PAUSED_VISION','unreliable_approach_observation')
                    self.pause_count+=1
                if self.lost_since is None:self.lost_since=t
                if t-self.lost_since>8.:self.fail('vision_timeout');return
            else:
                if observation.timestamp != self.last_frame:
                    self.good_frames+=1
                    self.last_frame=observation.timestamp
                if self.state=='PAUSED_VISION' and self.good_frames>=3:
                    self.transition(self.resume_state,'vision_reacquired')
                if self.state!='PAUSED_VISION':
                    self.lost_since=None
                    self._approach(observation,pose,requested)
        else:
            observation=None
            if not odom_ok:
                self.fail('odometry_unavailable');return
            if self.state=='ARM_IK':
                u=min(1.,self.elapsed/self.arm_duration)
                self.arm_target=self.home+(10*u**3-15*u**4+6*u**5)*(self.goal-self.home)
                if u>=1.:self.transition('LOCK')
            elif self.state=='LOCK':
                self.arm_target=self.goal.copy()
                if self.elapsed>=1. and np.max(abs(d.qpos[s.arm_q]-self.goal))<.10:
                    # Robot FK and odometry only; the face was latched before IK.
                    tcp_body=d.xmat[self.base_id].reshape(3,3).T @ (d.site_xpos[self.tcp_id]-d.qpos[:3])
                    T=pose.T_world_base
                    tcp=T[:3,3]+T[:3,:3]@tcp_body
                    n=np.asarray(self.arrival['normal_world'])
                    gap=float(n@(np.asarray(self.arrival['face_world_m'])-tcp)/(n@self.push_direction))
                    if not -.02 <= gap <= .35:
                        self.fail('invalid_planned_clearance');return
                    self.clearance=max(0.,gap)
                    self.push_start=T[:3,3].copy()
                    self.transition('PUSH')
                elif self.elapsed>4:self.fail('arm_not_locked')
            elif self.state in ('PUSH','STOP'):
                self.travel=float((pose.T_world_base[:3,3]-self.push_start)@self.push_direction)
                self.progress=max(0.,self.travel-self.clearance)
                if self.state=='PUSH':
                    if self.progress>=self.distance:
                        self.transition('STOP','odometry_distance_reached')
                    else:
                        requested[0]=self.speed
                        h=pose.T_world_base[:3,:3].T@self.push_direction
                        requested[2]=np.clip(1.5*np.arctan2(h[1],h[0]),-.25,.25)
                elif self.elapsed>=2.:self.transition('DONE','base_travel_complete')
        self.elapsed+=.02
        if t>80:self.fail('task_timeout')
        if self.state in ('DONE','FAILED'):return
        self.command+=np.clip(requested-self.command,-.01,.01)
        leg_target=self.policy.target(s,self.command)
        limits=m.actuator_ctrlrange[s.leg_a]
        for _ in range(4):
            d.ctrl[s.leg_a]=np.clip(20*(leg_target-d.qpos[s.leg_q])-1.5*d.qvel[s.leg_v],limits[:,0],limits[:,1])
            d.ctrl[s.arm_a]=self.arm_target
            mujoco.mj_step(m,d)
            tilt=float(np.arccos(np.clip(d.xmat[self.base_id,8],-1,1)))
            self.max_tilt=max(self.max_tilt,tilt)
            error=float(np.max(abs(d.qpos[s.arm_q]-self.arm_target)))
            self.max_arm_error=max(self.max_arm_error,error)
            self.arm_error_time=self.arm_error_time+m.opt.timestep if error>.15 else 0.
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():self.fail('nonfinite_state')
            elif tilt>.5:self.fail('robot_tilt')
            elif pose.T_world_base[2,3]<.18:self.fail('low_estimated_base_height')
            elif self.arm_error_time>.5:self.fail('arm_tracking_error')
            elif any(w.number for w in d.warning):self.fail('mujoco_warning')
            if self.failure:break
        relative = observation.in_base(pose) if observation and observation.reliable else None
        self.rows.append({'time':float(d.time),'state':self.state,'odom_push_stroke_m':self.progress,
                          'confidence':observation.confidence if observation else 0.,
                          'vision_reason':observation.reason if observation else ('disabled' if not self.needs_vision else 'no_frame'),
                          'command':self.command.tolist(),'arm_target':self.arm_target.tolist(),
                          'arm_actual':d.qpos[s.arm_q].tolist(),'odom_position':pose.T_world_base[:3,3].tolist(),
                          'visual_front_base':relative})

    def report(self):
        return dict(kind='vision_approach_odometry_push',policy=self.policy.identity,passed=self.state=='DONE' and self.failure is None,
                    state=self.state,failure=self.failure,simulated_seconds=float(self.scene.data.time),
                    target_distance_m=self.distance,odom_push_stroke_m=self.progress,
                    base_travel_m=self.travel, planned_clearance_m=self.clearance, arrival=self.arrival,
                    pause_count=self.pause_count,maximum_base_tilt_rad=self.max_tilt,
                    maximum_arm_tracking_error_rad=self.max_arm_error,
                    ik_target_base_m=None if self.ik_target is None else self.ik_target.tolist(),
                    ik_error_m=self.ik_error,transitions=self.transitions)
