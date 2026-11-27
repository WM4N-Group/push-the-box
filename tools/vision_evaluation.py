"""Privileged simulation evaluation. Metrics never feed back into control."""
import mujoco
import numpy as np


class VisionEvaluation:
    def __init__(self, scene):
        self.scene=scene
        self.box=scene.model.body('push_box').id
        self.base=scene.model.body('base').id
        self.fingers={scene.model.body(n).id for n in ('link7','link8')}
        self.feet={scene.model.body(n+'_foot').id for n in ('FL','FR','RL','RR')}
        self.start=scene.data.xpos[self.box].copy()
        self.last_obs=-1
        self.plane_errors=[];self.normal_errors=[];self.odom_errors=[]
        self.max_box_tilt=0.;self.contact_ticks=0;self.bad_contacts=set()

    def update(self, observation, pose):
        m,d=self.scene.model,self.scene.data
        self.max_box_tilt=max(self.max_box_tilt,float(np.arccos(np.clip(d.xmat[self.box,8],-1,1))))
        # Compare only capture-time data, called BEFORE physics advances.
        if observation and observation.reliable and observation.timestamp!=self.last_obs:
            R=d.xmat[self.box].reshape(3,3)
            face=d.xpos[self.box]-R[:,0]*.2
            self.plane_errors.append(abs(float(observation.normal_world@(observation.center_world-face))))
            self.normal_errors.append(float(np.arccos(np.clip(observation.normal_world@R[:,0],-1,1))))
            self.odom_errors.append(float(np.linalg.norm(pose.T_world_base[:3,3]-d.qpos[:3])))
            self.last_obs=observation.timestamp
        touch=False
        for i,c in enumerate(d.contact):
            a,b=(int(m.geom_bodyid[g]) for g in (c.geom1,c.geom2))
            f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
            force=np.linalg.norm(f[:3])
            if self.box in (a,b) and (b if a==self.box else a) in self.fingers:
                touch |= force>1
            elif 0 in (a,b) and (b if a==0 else a) in self.feet|{self.box}:continue
            elif force>5:self.bad_contacts.add((m.body(a).name,m.body(b).name))
        self.contact_ticks+=int(touch)

    def report(self, direction, requested):
        delta=self.scene.data.xpos[self.box]-self.start
        along=float(delta@direction) if direction is not None else float(delta[0])
        return dict(true_box_displacement_m=delta.tolist(),true_along_push_direction_m=along,
                    physical_success=along>=requested-.03 and self.contact_ticks>10 and self.max_box_tilt<.4 and not self.bad_contacts,
                    maximum_box_tilt_rad=self.max_box_tilt,contact_seconds=self.contact_ticks*.02,
                    unexpected_contact_pairs_over_5N=sorted(self.bad_contacts),
                    plane_error_p95_m=float(np.quantile(self.plane_errors,.95)) if self.plane_errors else None,
                    normal_error_p95_rad=float(np.quantile(self.normal_errors,.95)) if self.normal_errors else None,
                    odometry_error_p95_m=float(np.quantile(self.odom_errors,.95)) if self.odom_errors else None)
