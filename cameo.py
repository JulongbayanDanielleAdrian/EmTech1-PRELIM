import cv2
import numpy as np
import filters
from managers import WindowManager, CaptureManager

class Cameo(object):
    def __init__(self):
        self._windowManager = WindowManager('Cameo', self.onKeypress)
        self._captureManager = CaptureManager(cv2.VideoCapture(0),
                                              self._windowManager, True)
        self._curveFilter = filters.BGRPortraCurveFilter()

        # Toggle flags
        self.useEdges = False       # strokeEdges filter
        self.useCurve = False       # curve filter
        self.useContours = False    # contours on video
        self.useCircles = False     # circle detection
        self.useEdgesOnly = False   # show only edges
        self.useContoursOnly = False # show only contours
        
    def run(self):
        """Run the main loop with toggles."""
        self._windowManager.createWindow()
        while self._windowManager.isWindowCreated:
            self._captureManager.enterFrame()
            frame = self._captureManager.frame

            if frame is not None:
                # Make a clean grayscale copy for detection
                detection_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # --- Edges Only View ---
                if self.useEdgesOnly:
                    edges = cv2.Canny(detection_gray, 50, 150)
                    frame[:] = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

                # --- Contours Only View ---
                elif self.useContoursOnly:
                    blurred = cv2.GaussianBlur(detection_gray, (5, 5), 1.5)
                    edges = cv2.Canny(blurred, 50, 150)
                    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                                   cv2.CHAIN_APPROX_SIMPLE)
                    contour_canvas = np.zeros_like(frame)
                    cv2.drawContours(contour_canvas, contours, -1, (0, 255, 0), 2)
                    frame[:] = contour_canvas

                else:
                    # --- Part 1: Filters ---
                    if self.useEdges:
                        filters.strokeEdges(frame, frame)
                    if self.useCurve:
                        self._curveFilter.apply(frame, frame)

                    # --- Part 2: Contours (on video) ---
                    if self.useContours:
                        blurred = cv2.GaussianBlur(detection_gray, (5, 5), 1.5)
                        edges = cv2.Canny(blurred, 50, 150)
                        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                                       cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)

                    # --- Part 3: Circles ---
                    if self.useCircles:
                        gray_blur = cv2.medianBlur(detection_gray, 5)
                        circles = cv2.HoughCircles(
                            gray_blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=50,
                            param1=100, param2=60, minRadius=20, maxRadius=100
                        )
                        if circles is not None:
                            circles = np.round(circles[0, :]).astype("int")
                            for (x, y, r) in circles:
                                cv2.circle(frame, (x, y), r, (0, 255, 0), 2)
                                cv2.circle(frame, (x, y), 2, (0, 0, 255), 3)

            self._captureManager.exitFrame()
            self._windowManager.processEvents()
            
    def onKeypress(self, keycode):
        """Handle a keypress.
        space  -> Take a screenshot.
        tab    -> Start/stop recording.
        1      -> Toggle edge filter.
        2      -> Toggle curve filter.
        3      -> Toggle contour detection (on video).
        4      -> Toggle circle detection.
        5      -> Edges Only (Canny).
        6      -> Contours Only (black background).
        escape -> Quit.
        """
        if keycode == 32:  # space
            self._captureManager.writeImage('screenshot.png')
        elif keycode == 9:  # tab
            if not self._captureManager.isWritingVideo:
                self._captureManager.startWritingVideo('screencast.avi')
            else:
                self._captureManager.stopWritingVideo()
        elif keycode == ord('1'):
            self.useEdges = not self.useEdges
            print("Edge filter:", self.useEdges)
        elif keycode == ord('2'):
            self.useCurve = not self.useCurve
            print("Curve filter:", self.useCurve)
        elif keycode == ord('3'):
            self.useContours = not self.useContours
            print("Contours on video:", self.useContours)
        elif keycode == ord('4'):
            self.useCircles = not self.useCircles
            print("Circles:", self.useCircles)
        elif keycode == ord('5'):
            # Edges only disables others
            self.useEdgesOnly = not self.useEdgesOnly
            self.useContoursOnly = False
            print("Edges Only:", self.useEdgesOnly)
        elif keycode == ord('6'):
            # Contours only disables others
            self.useContoursOnly = not self.useContoursOnly
            self.useEdgesOnly = False
            print("Contours Only:", self.useContoursOnly)
        elif keycode == 27:  # escape
            self._windowManager.destroyWindow()

if __name__ == "__main__":
    Cameo().run()
