"""Markerless box front estimation from RGB and registered metric depth only."""
from dataclasses import dataclass
import cv2
import numpy as np
from rgbd_camera import RGBDFrame


@dataclass
class BoxObservation:
    timestamp: float
    reliable: bool
    reason: str
    confidence: float = 0.
    center_world: object = None
    normal_world: object = None  # Points into box, i.e. desired push direction.
    region_world: object = None  # Four corners of inset visible front-face rectangle.
    width_m: float = 0.
    height_m: float = 0.
    rms_m: float = 0.
    inlier_ratio: float = 0.
    valid_depth_fraction: float = 0.

    def in_base(self, pose):
        if not self.reliable:
            return None
        R=pose.T_world_base[:3,:3];p=pose.T_world_base[:3,3]
        normal=R.T@self.normal_world
        return dict(center_m=(R.T@(self.center_world-p)).tolist(), normal_inward=normal.tolist(),
                    yaw_rad=float(np.arctan2(normal[1],normal[0])),
                    push_region_m=((self.region_world-p)@R).tolist())


class BoxPerception:
    def __init__(self, config):
        self.cfg = config['segmentation']
        self.rng = np.random.default_rng(config['seed']+2)
        self.mask = None
        self.previous = None

    def estimate(self, frame: RGBDFrame):
        frame.validate()
        t = frame.timestamp
        if not frame.pose.reliable or frame.pose.position_std_m > .07:
            return BoxObservation(t,False,'odometry_unreliable')
        c = self.cfg
        hsv = cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv,np.asarray(c['hsv_lower'],np.uint8),np.asarray(c['hsv_upper'],np.uint8))
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates = [i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA] >= c['min_pixels']]
        self.mask = mask
        if not candidates:
            return BoxObservation(t,False,'box_not_segmented')
        candidates.sort(key=lambda i:stats[i,cv2.CC_STAT_AREA],reverse=True)
        if len(candidates)>1 and stats[candidates[1],cv2.CC_STAT_AREA]>.4*stats[candidates[0],cv2.CC_STAT_AREA]:
            return BoxObservation(t,False,'ambiguous_boxes')
        mask = np.uint8(labels==candidates[0])*255
        mask = cv2.erode(mask,np.ones((3,3),np.uint8))
        self.mask = mask
        selected = (mask>0)&np.isfinite(frame.depth_m)&(frame.depth_m>0)
        fraction = np.sum(selected)/max(1,np.sum(mask>0))
        if fraction<c['min_depth_fraction'] or selected.sum()<200:
            return BoxObservation(t,False,'insufficient_depth',valid_depth_fraction=float(fraction))
        xyz = frame.intrinsics.deproject(frame.depth_m)[selected]
        T = frame.pose.T_world_base@frame.T_base_color
        pts = xyz@T[:3,:3].T+T[:3,3]
        sample = pts[self.rng.choice(len(pts),min(1800,len(pts)),replace=False)]
        forward = frame.pose.T_world_base[:3,0]
        best = None
        # RANSAC selects a near-vertical face directed toward the front camera.
        for _ in range(70):
            triple = sample[self.rng.choice(len(sample),3,replace=False)]
            n = np.cross(triple[1]-triple[0],triple[2]-triple[0])
            norm = np.linalg.norm(n)
            if norm<1e-5: continue
            n/=norm
            if n@forward<0:n=-n
            if abs(n[2])>.35 or n@forward<.65:continue
            inliers = np.abs((sample-triple[0])@n)<c['plane_threshold_m']
            if best is None or inliers.sum()>best[0]:best=(inliers.sum(),inliers,n)
        if best is None or best[0]/len(sample)<c['min_inlier_ratio']:
            return BoxObservation(t,False,'no_reliable_front_plane',valid_depth_fraction=float(fraction))
        points = sample[best[1]]
        center = points.mean(axis=0)
        _,_,vh = np.linalg.svd(points-center,full_matrices=False)
        n=vh[-1]
        if n@forward<0:n=-n
        inliers = np.abs((pts-center)@n)<c['plane_threshold_m']
        points=pts[inliers]
        rms=float(np.sqrt(np.mean(((points-center)@n)**2)))
        ratio=float(inliers.mean())
        lateral=np.cross([0,0,1.],n); lateral/=np.linalg.norm(lateral)
        up=np.cross(n,lateral)
        a=points@lateral; b=points@up
        low=np.quantile(np.column_stack((a,b)),.01,axis=0)
        high=np.quantile(np.column_stack((a,b)),.99,axis=0)
        width,height=high-low
        plane=float(np.median(points@n))
        center=n*plane+lateral*(low[0]+high[0])/2+up*(low[1]+high[1])/2
        margin=c['edge_margin_m']
        if rms>c['max_rms_m'] or width<.13 or height<.12 or width>1.2 or height>1.2 or abs(n[2])>.25:
            return BoxObservation(t,False,'plane_quality_or_region',rms_m=rms,inlier_ratio=ratio)
        lo,hi=low+margin,high-margin
        region=np.array([n*plane+lateral*x+up*y for x,y in [(lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1])]])
        if self.previous is not None and t-self.previous.timestamp<.5:
            prev=self.previous
            normal_change=np.arccos(np.clip(n@prev.normal_world,-1,1))
            plane_change=abs(n@(center-prev.center_world))
            if normal_change>.22 or plane_change>.10:
                return BoxObservation(t,False,'temporal_outlier')
        confidence=float(min(1.,ratio/.9)*min(1.,fraction/.75)*np.exp(-rms/.01))
        obs=BoxObservation(t,confidence>=.5,'ok' if confidence>=.5 else 'low_confidence',confidence,
                           center,n,region,float(width),float(height),rms,ratio,float(fraction))
        if obs.reliable:self.previous=obs
        return obs

    def overlay(self, frame, obs):
        image=cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2BGR)
        if self.mask is not None:
            contours,_=cv2.findContours(self.mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image,contours,-1,(0,255,255),1)
        if obs.reliable:
            T=np.linalg.inv(frame.pose.T_world_base@frame.T_base_color)
            p=obs.region_world@T[:3,:3].T+T[:3,3]
            k=frame.intrinsics
            uv=np.column_stack((k.fx*p[:,0]/p[:,2]+k.cx,k.fy*p[:,1]/p[:,2]+k.cy)).astype(np.int32)
            cv2.polylines(image,[uv],True,(0,255,0),2)
        cv2.putText(image,f'{obs.reason} conf={obs.confidence:.2f} depth={obs.valid_depth_fraction:.2f}',(10,25),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        return image

    def diagnostic(self, frame, obs):
        rgb=self.overlay(frame,obs)
        z=frame.depth_m
        scaled=(np.clip(np.nan_to_num(z,nan=0.)/2.,0,1)*255).astype(np.uint8)
        depth=cv2.applyColorMap(scaled,cv2.COLORMAP_TURBO)
        depth[~np.isfinite(z)]=0
        cv2.putText(depth,'Aligned optical-Z depth: 0..2m; black=missing',(10,25),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        return np.concatenate((rgb,depth),axis=1)
