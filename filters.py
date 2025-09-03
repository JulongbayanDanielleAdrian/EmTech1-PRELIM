import cv2
import numpy as np

def strokeEdges(src, dst, blurKsize=7, edgeKsize=5):
    """
    Apply an edge-stroking effect by blurring + Laplacian edges.
    """
    if blurKsize >= 3:
        blurredSrc = cv2.medianBlur(src, blurKsize)
        graySrc = cv2.cvtColor(blurredSrc, cv2.COLOR_BGR2GRAY)
    else:
        graySrc = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

    cv2.Laplacian(graySrc, cv2.CV_8U, graySrc, ksize=edgeKsize)
    normalizedInverseAlpha = (1.0 / 255) * (255 - graySrc)
    channels = cv2.split(src)
    for channel in channels:
        channel[:] = channel * normalizedInverseAlpha
    cv2.merge(channels, dst)

class VFuncFilter:
    """Apply a function to each pixel value."""
    def __init__(self, vfunc=np.vectorize(lambda x: x)):
        self._vfunc = vfunc
        self._lookupArray = np.array([self._vfunc(i) for i in range(256)]).clip(0,255).astype('uint8')

    def apply(self, src, dst):
        cv2.LUT(src, self._lookupArray, dst)

class curveFilter(VFuncFilter):
    """Apply tone curve filter."""
    def __init__(self, points):
        fullRange = np.arange(0, 256)
        xp, yp = zip(*points)
        curve = np.interp(fullRange, xp, yp).clip(0, 255)
        super().__init__(np.vectorize(lambda x: curve[x]))

class BGRPortraCurveFilter:
    """Portrait-style curve filter."""
    def __init__(self):
        self._bCurve = curveFilter([(0,0),(64,70),(128,140),(192,210),(255,255)])
        self._gCurve = curveFilter([(0,0),(64,65),(128,135),(192,200),(255,255)])
        self._rCurve = curveFilter([(0,0),(64,60),(128,120),(192,190),(255,255)])

    def apply(self, src, dst):
        b,g,r = cv2.split(src)
        self._bCurve.apply(b, b)
        self._gCurve.apply(g, g)
        self._rCurve.apply(r, r)
        cv2.merge([b,g,r], dst)
