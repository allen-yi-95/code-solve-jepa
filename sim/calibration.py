import numpy as np

W, H = 1024, 768

def cameras():
    out = {}
    for key, eye, aim, f in [
        ('top', [.48, 0, .90], [.48, 0, 0], 1080.),
        ('front', [.48,-.72,.45], [.48,0,.085], 1100.),
        ('side', [1.17,0,.40], [.48,0,.09], 1000.),
    ]:
        eye = np.array(eye)
        forward = np.array(aim) - eye
        forward /= np.linalg.norm(forward)
        right = np.array([1.,0,0]) if key == 'top' else np.cross(forward,[0.,0.,1.])
        right /= np.linalg.norm(right)
        out[key] = dict(K=np.array([[f,0,(W-1)/2],[0,f,(H-1)/2],[0,0,1.]]),
                        R=np.stack([right,np.cross(forward,right),forward]),eye=eye)
    return out
