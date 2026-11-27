"""Calibrated rectified RGB-D interface and MuJoCo camera/odometry adapters.

Optical axes: +X right, +Y down, +Z forward. Depth is optical Z in metres,
not Euclidean range. No object IDs or simulation segmentation enter frames.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np


def rpy_rotation(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str

    @classmethod
    def from_dict(cls, value):
        if value.get('distortion_model') != 'rectified':
            raise ValueError('Provide rectified RGB/depth intrinsics; raw distorted images require rectification first')
        k = cls(**{key: value[key] for key in cls.__dataclass_fields__})
        if not isinstance(k.width,int) or not isinstance(k.height,int) or k.width < 16 or k.height < 16 or k.fx <= 0 or k.fy <= 0 or not np.isfinite([k.fx,k.fy,k.cx,k.cy]).all():
            raise ValueError('Invalid camera intrinsics')
        return k

    def deproject(self, depth):
        v, u = np.indices(depth.shape)
        return np.stack(((u-self.cx)*depth/self.fx, (v-self.cy)*depth/self.fy, depth), axis=-1)


@dataclass
class PoseEstimate:
    timestamp: float
    T_world_base: np.ndarray
    position_std_m: float
    reliable: bool = True


@dataclass
class RGBDFrame:
    timestamp: float
    sequence: int
    rgb: np.ndarray
    depth_m: np.ndarray  # Registered to rectified RGB; missing depth = NaN.
    intrinsics: Intrinsics
    T_base_color: np.ndarray
    pose: PoseEstimate  # Time-synchronised robot odometry, not object state.
    depth_timestamp: float

    def validate(self):
        k = self.intrinsics
        if self.rgb.shape != (k.height,k.width,3) or self.rgb.dtype != np.uint8 or self.depth_m.shape != self.rgb.shape[:2]:
            raise ValueError('RGB-D dimensions or RGB encoding do not match intrinsics')
        if abs(self.timestamp-self.depth_timestamp) > .02 or abs(self.timestamp-self.pose.timestamp) > .02:
            raise ValueError('Unsynchronised RGB/depth/odometry')
        if not np.isfinite([self.timestamp,self.depth_timestamp,self.pose.timestamp]).all():
            raise ValueError('Nonfinite frame timestamps')
        if self.T_base_color.shape != (4,4):
            raise ValueError('Expected T_base_color 4x4 transform')
        for transform in (self.T_base_color,self.pose.T_world_base):
            if transform.shape!=(4,4) or not np.isfinite(transform).all() or not np.allclose(transform[3],[0,0,0,1]):
                raise ValueError('Invalid RGB-D/odometry transform')
            R=transform[:3,:3]
            if not np.allclose(R.T@R,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1.,atol=1e-5):
                raise ValueError('Expected a proper camera/odometry rotation')
        if not np.isfinite(self.pose.position_std_m) or self.pose.position_std_m<0:
            raise ValueError('Invalid odometry uncertainty')


def frame_from_registered(rgb, depth, intrinsics, T_base_color, pose, timestamp,
                          depth_timestamp, sequence=0, depth_unit_m=1.):
    """Hardware/ROS/replay entry point for rectified RGB and depth aligned to RGB.

    Pass RGB8 (not BGR), uint16 depth with its sensor unit, or float metres.
    Registration must use factory depth/color extrinsics (or register_depth).
    Invalid zeros/infinities become NaN. Odometry must be interpolated to capture.
    """
    if not np.isfinite(depth_unit_m) or depth_unit_m<=0:
        raise ValueError('depth_unit_m must be positive metres per depth unit')
    depth_m=np.asarray(depth,dtype=np.float32)*depth_unit_m
    depth_m[(depth_m<=0)|~np.isfinite(depth_m)]=np.nan
    frame=RGBDFrame(float(timestamp),sequence,np.asarray(rgb).copy(),depth_m,intrinsics,
                    np.asarray(T_base_color,dtype=float).copy(),pose,float(depth_timestamp))
    frame.validate()
    return frame


def save_frame(frame, path):
    """Portable non-pickle RGB-D recording for simulated or real sensor frames."""
    frame.validate()
    metadata=dict(timestamp=frame.timestamp,depth_timestamp=frame.depth_timestamp,sequence=frame.sequence,
                  intrinsics={**asdict(frame.intrinsics),'distortion_model':'rectified'},
                  pose_timestamp=frame.pose.timestamp,position_std_m=frame.pose.position_std_m,
                  pose_reliable=frame.pose.reliable)
    np.savez_compressed(path,rgb=frame.rgb,depth_m=frame.depth_m,T_base_color=frame.T_base_color,
                        T_world_base=frame.pose.T_world_base,metadata=json.dumps(metadata))


def load_frame(path):
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']))
        pose=PoseEstimate(meta['pose_timestamp'],data['T_world_base'],meta['position_std_m'],meta['pose_reliable'])
        return frame_from_registered(data['rgb'],data['depth_m'],Intrinsics.from_dict(meta['intrinsics']),
                                     data['T_base_color'],pose,meta['timestamp'],meta['depth_timestamp'],meta['sequence'])


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    Intrinsics.from_dict(cfg['color']); Intrinsics.from_dict(cfg['depth'])
    if cfg['schema'] != 'rgbd-camera-v1' or not 0 < cfg['perception_hz'] <= cfg['fps']:
        raise ValueError('Invalid camera schema or frame rates')
    T = np.asarray(cfg['T_color_depth'], dtype=float)
    if T.shape != (4,4) or not np.isfinite(T).all() or not np.allclose(T[3], [0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3], np.eye(3), atol=1e-6):
        raise ValueError('Invalid rigid depth-to-color transform')
    for key in ('dropout','edge_dropout','frame_dropout'):
        if not 0 <= cfg['depth_model'][key] <= 1:
            raise ValueError('Depth dropout probabilities must be in [0,1]')
    noise=cfg['depth_model']
    if not 0<noise['min_m']<noise['max_m'] or noise['unit_m']<=0 or min(noise['sigma0_m'],noise['sigma_z2'])<0:
        raise ValueError('Invalid metric depth noise/range parameters')
    return cfg


def mount_transform(cfg):
    # Optional measured optical transform takes precedence over convenience xyz/rpy.
    if 'T_base_color' in cfg:
        T = np.asarray(cfg['T_base_color'], dtype=float)
        if T.shape != (4,4) or not np.allclose(T[3], [0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3], np.eye(3), atol=1e-6):
            raise ValueError('Invalid T_base_color')
        return T
    T = np.eye(4)
    optical_to_link = np.array([[0,0,1],[-1,0,0],[0,-1,0]])
    T[:3,:3] = rpy_rotation(np.deg2rad(cfg['mount']['rpy_deg'])) @ optical_to_link
    T[:3,3] = cfg['mount']['xyz_m']
    return T


def camera_model(scene_path, cfg):
    """Expand scene include once, adding cameras without modifying the robot asset."""
    path = Path(scene_path)
    scene = ET.parse(path).getroot()
    include = scene.find('include')
    robot = ET.parse(path.parent/include.attrib['file']).getroot()
    scene.remove(include)
    for child in list(robot):
        if child.tag in ('worldbody','asset') and scene.find(child.tag) is not None:
            existing = scene.find(child.tag)
            existing[:] = list(child) + list(existing)
        else:
            scene.append(child)
    for mesh in scene.findall('.//mesh[@file]'):
        mesh.set('file', str((path.parent/mesh.attrib['file']).resolve()))
    visual=scene.find('visual')
    if visual is None:visual=ET.SubElement(scene,'visual')
    settings=visual.find('global')
    if settings is None:settings=ET.SubElement(visual,'global')
    settings.set('offwidth',str(max(int(settings.get('offwidth','640')),cfg['color']['width'],cfg['depth']['width'])))
    settings.set('offheight',str(max(int(settings.get('offheight','480')),cfg['color']['height'],cfg['depth']['height'])))
    # The coloured target site is deliberately absent in the vision scene.
    box = scene.find(".//body[@name='push_box']")
    for site in list(box.findall('site')):
        box.remove(site)
    base = scene.find(".//body[@name='base']")
    Tbc = mount_transform(cfg)
    for stream, T in [('color',Tbc), ('depth',Tbc@np.asarray(cfg['T_color_depth']))]:
        k = Intrinsics.from_dict(cfg[stream])
        R = T[:3,:3] @ np.diag([1.,-1.,-1.])  # Optical -> MuJoCo camera (+Y up,-Z forward).
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.reshape(-1))
        # MuJoCo principalpixel shifts the frustum; image principal point moves
        # oppositely in X (and camera +Y is up, image +Y is down).
        ET.SubElement(base, 'camera', name='front_'+stream, pos=' '.join(map(str,T[:3,3])),
                      quat=' '.join(map(str,quat)), resolution=f'{k.width} {k.height}',
                      sensorsize=f'{k.width*.00001} {k.height*.00001}',
                      focalpixel=f'{k.fx} {k.fy}', principalpixel=f'{(k.width-1)/2-k.cx} {k.cy-(k.height-1)/2}')
    return mujoco.MjModel.from_xml_string(ET.tostring(scene,encoding='unicode'))


def register_depth(depth, kd, kc, Tcd):
    """Project depth points into color with a nearest-surface z buffer; keep holes."""
    points = kd.deproject(depth).reshape(-1,3)
    points = points[np.isfinite(points).all(axis=1)] @ Tcd[:3,:3].T + Tcd[:3,3]
    points = points[points[:,2] > 0]
    u = np.rint(kc.fx*points[:,0]/points[:,2]+kc.cx).astype(int)
    v = np.rint(kc.fy*points[:,1]/points[:,2]+kc.cy).astype(int)
    valid = (u>=0)&(u<kc.width)&(v>=0)&(v<kc.height)
    result = np.full(kc.width*kc.height, np.inf, dtype=np.float32)
    np.minimum.at(result, v[valid]*kc.width+u[valid], points[valid,2])
    result[~np.isfinite(result)] = np.nan
    return result.reshape(kc.height,kc.width)


class SimOdometry:
    """Explicit simulated estimator: integrated noisy body velocity + IMU attitude.

    Uses robot velocity/orientation as simulated sensors. Never reads world
    robot translation after initialization, or any box pose. Replace with EKF/VIO.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.cfg['seed']+1)
        self.p = np.array([0.,0.,.32])
        self.time = 0.
        self.pose = PoseEstimate(0.,np.eye(4), .001)
        self.pose.T_world_base[:3,3] = self.p

    def update(self, timestamp, rotation, velocity_world):
        dt = timestamp-self.time
        if dt < -1e-9:
            raise ValueError('Odometry time went backwards; reset estimator')
        c = self.cfg['odometry']
        R = rpy_rotation([0,0,c['yaw_drift_rad_s']*timestamp]) @ rotation
        if dt > 0:
            vb = rotation.T@velocity_world + np.asarray(c['velocity_bias_body_m_s']) + self.rng.normal(0,c['velocity_noise_std_m_s'],3)
            self.p += R@vb*dt
        T = np.eye(4); T[:3,:3]=R; T[:3,3]=self.p
        self.time = timestamp
        self.pose = PoseEstimate(timestamp,T,.001+.0007*timestamp, True)
        return self.pose


class MujocoRGBD:
    def __init__(self, model, cfg):
        self.cfg, self.model = cfg, model
        self.kc = Intrinsics.from_dict(cfg['color']); self.kd = Intrinsics.from_dict(cfg['depth'])
        self.Tbc = mount_transform(cfg)
        self.Tcd = np.asarray(cfg['T_color_depth'])
        self.color = mujoco.Renderer(model,height=self.kc.height,width=self.kc.width)
        self.depth = mujoco.Renderer(model,height=self.kd.height,width=self.kd.width)
        self.depth.enable_depth_rendering()
        self.option = mujoco.MjvOption()
        self.option.geomgroup[3] = 0
        self.option.sitegroup[:] = 0
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.cfg['seed'])
        self.sequence = 0
        self.last_capture = -1.
        self.blackouts = []

    def read(self, data, pose):
        c = self.cfg['depth_model']
        self.color.update_scene(data,camera='front_color',scene_option=self.option)
        rgb = self.color.render().copy()
        self.depth.update_scene(data,camera='front_depth',scene_option=self.option)
        z = self.depth.render().copy()
        valid = (z>=c['min_m']) & (z<=c['max_m'])
        edge = np.maximum(np.abs(np.diff(z,axis=0,prepend=z[:1])), np.abs(np.diff(z,axis=1,prepend=z[:,:1]))) > .025
        holes = self.rng.random(z.shape) < c['dropout']
        holes |= edge & (self.rng.random(z.shape) < c['edge_dropout'])
        z += self.rng.normal(size=z.shape)*(c['sigma0_m'] + c['sigma_z2']*np.minimum(z,c['max_m'])**2)
        z = np.rint(z/c['unit_m'])*c['unit_m']
        z[~valid|holes] = np.nan
        if self.rng.random() < c['frame_dropout'] or any(a<=data.time<b for a,b in self.blackouts):
            z[:] = np.nan
        aligned = register_depth(z,self.kd,self.kc,self.Tcd)
        frame = RGBDFrame(float(data.time),self.sequence,rgb,aligned,self.kc,self.Tbc.copy(),pose,float(data.time))
        frame.validate()
        self.sequence += 1
        self.last_capture = data.time
        return frame

    def close(self):
        self.color.close(); self.depth.close()
