"""Pixel-space segment operations shared by preparation and audit tools."""
import math


def crossing(a,b,c,d):
    ax,ay=a;bx,by=b;cx,cy=c;dx,dy=d
    ux,uy=bx-ax,by-ay;vx,vy=dx-cx,dy-cy
    determinant=ux*vy-uy*vx
    if not determinant:
        return None
    t=((cx-ax)*vy-(cy-ay)*vx)/determinant
    s=((cx-ax)*uy-(cy-ay)*ux)/determinant
    # Exclude tiny duplicate-point jitter and shared endpoints.
    if 0<t<1 and 0<s<1 and min(t,1-t)*math.hypot(ux,uy)>3 and min(s,1-s)*math.hypot(vx,vy)>3:
        return [ax+t*ux,ay+t*uy]
    return None


def clip_segment(a,b,width,height):
    dx,dy=b[0]-a[0],b[1]-a[1]
    lo,hi=0.,1.
    for p,q in [(-dx,a[0]),(dx,width-a[0]),(-dy,a[1]),(dy,height-a[1])]:
        if p==0:
            if q<0:return None
        elif p<0:lo=max(lo,q/p)
        else:hi=min(hi,q/p)
    if lo>hi:return None
    return [(a[0]+lo*dx,a[1]+lo*dy),(a[0]+hi*dx,a[1]+hi*dy)]


